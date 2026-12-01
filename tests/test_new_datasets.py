"""QuALITY ("longctx") and GSM8K in the matrix: plans, split ids and the chain on a tiny model. CPU only."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "search"))

from arm_parity_fakes import STOP_IDS, VOCAB, RoundTripTokenizer  # noqa: E402
from harness import condition_runner as runner  # noqa: E402
from harness.arm_parity import force_stop_at_step, make_tiny_model  # noqa: E402
from harness.condition_plan import make_plan  # noqa: E402
from hp_common import DEV_SIZE, DONOR_SIZE, POOL_SIZE, TEST_SIZE, get_question_ids  # noqa: E402

BUDGET = 8


def params(**changes):
    base = {"model": "Qwen/Qwen2.5-7B-Instruct", "dataset": "gsm8k", "layout": "chain", "relay": "cache", "arm": "real",
            "prompt_template": "v2_neutral_b", "max_new_tokens": BUDGET, "few_shot": 0}
    base.update(changes)
    return base


# ── plans ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("changes, config", [
    ({}, "A"), ({"arm": "none"}, "A_audit_dropped"), ({"arm": "wrong"}, "A_audit_length_matched"),
    ({"arm": "zeroed"}, "A_audit_zeroed"), ({"arm": "random"}, "A_audit_random"), ({"relay": "text"}, "text_agent"),
])
def test_gsm8k_receivers_see_the_whole_question(changes, config):
    plan = make_plan(params(**changes))
    assert (plan.dataset, plan.config_name) == ("gsm8k", config)
    assert plan.needs_donor_pool == (changes.get("arm") == "wrong")


@pytest.mark.parametrize("changes", [{"hidden_gold": 1}, {"hidden_gold": 0}, {"content_matched": True},
                                     {"frac_zeroed": 0.1}])
def test_gsm8k_has_no_passages_to_hide_or_damage(changes):
    with pytest.raises(NotImplementedError, match="gsm8k"):
        make_plan(params(**changes))


@pytest.mark.parametrize("layout", ["fanin", "delegation"])
def test_gsm8k_has_no_fanin_or_delegation(layout):
    with pytest.raises(NotImplementedError, match="HotpotQA only"):
        make_plan(params(layout=layout))


@pytest.mark.parametrize("changes, config", [
    ({}, "A_nopass"), ({"arm": "none"}, "A_nopass_audit_dropped"), ({"arm": "wrong"}, "A_nopass_audit_length_matched"),
    ({"relay": "text"}, "text_agent_nopass"),
])
def test_longctx_is_quality_and_its_receivers_do_not_see_the_article(changes, config):
    plan = make_plan(params(dataset="longctx", **changes))
    assert (plan.dataset, plan.config_name) == ("quality", config)


# ── split ids ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("dataset", sorted(POOL_SIZE))
def test_test_dev_and_donor_ids_never_overlap(dataset):
    test, dev = set(get_question_ids(dataset, "test")), set(get_question_ids(dataset, "dev"))
    donors = set(range(TEST_SIZE, TEST_SIZE + DONOR_SIZE))
    assert len(test) == TEST_SIZE and len(dev) == DEV_SIZE
    assert not (test & dev) and not (test & donors) and not (dev & donors)
    assert max(dev) < POOL_SIZE[dataset]


def test_the_donor_count_of_the_split_ids_is_the_runners():
    assert DONOR_SIZE == runner.DONOR_COUNT and TEST_SIZE == runner.DONOR_START


# ── the chain on a tiny model ───────────────────────────────────────────────


def gsm8k_sample(index):
    return {"question": f"Janet has {index} apples and buys 4 more at the market. How many apples does she have now?",
            "answer": str(index + 4)}


def quality_sample(index):
    article = f"A long article number {index}. " + "It goes on and on. " * 5
    options = "A. seven\nB. ten\nC. twelve\nD. one"
    return {"question": f"Context:\n{article}\n\nQuestion: How many {index}?\n\nOptions:\n{options}", "answer": "B",
            "article_id": f"art{index}", "split": "test" if index < 4 else "donor"}


def make_context(tmp_path, samples):
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    force_stop_at_step(model, STOP_IDS["qwen"][0], 6)
    return runner.RunContext(model=model, tokenizer=RoundTripTokenizer("qwen"), data=samples, device="cpu",
                             log_root=tmp_path / "logs", pool_root=tmp_path / "pools", donor_start=4, donor_count=4)


def run_rows(context, **changes):
    condition = params(**changes)
    plan = make_plan(condition)
    runner.run_plan(plan, condition, [0, 1], 0, context)
    return runner.read_log(runner.condition_log_path(plan, 0, context.log_root))


@pytest.mark.parametrize("changes", [{}, {"arm": "none"}, {"arm": "wrong"}, {"arm": "zeroed"}, {"relay": "text"}], ids=str)
def test_gsm8k_chain_runs_and_each_receiver_prompt_holds_the_whole_question(tmp_path, changes):
    context = make_context(tmp_path, [gsm8k_sample(i) for i in range(8)])
    rows = run_rows(context, **changes)
    assert len(rows) == 2 and all(row["skip_reason"] is None and row["score"] in (0, 1) for row in rows)
    for row in rows:
        assert row["article_id"] is None
        for agent in row["agents"]:
            assert row["question"] in agent["prompt"]
        assert "may or may not include earlier" in row["agents"][2]["prompt"]


@pytest.mark.parametrize("changes", [{}, {"arm": "none"}, {"arm": "wrong"}, {"relay": "text"}], ids=str)
def test_quality_chain_runs_logs_the_article_and_hides_the_article_from_the_receivers(tmp_path, changes):
    context = make_context(tmp_path, [quality_sample(i) for i in range(8)])
    rows = run_rows(context, dataset="longctx", **changes)
    assert [row["article_id"] for row in rows] == ["art0", "art1"]
    assert [row["article_split"] for row in rows] == ["test", "test"]
    for row in rows:
        assert row["skip_reason"] is None
        assert "A long article" in row["agents"][0]["prompt"]
        for agent in row["agents"][1:]:
            assert "A long article" not in agent["prompt"].split("<|im_start|>user")[-1]
            assert "Options:" in agent["prompt"]


def test_a_gsm8k_answer_with_boxed_or_hash_marks_is_scored_by_the_numeric_scorer():
    from lakv.evaluator import score_sample
    assert score_sample("gsm8k", "so \\boxed{12}", "12")[1] is True
    assert score_sample("gsm8k", "work work\n#### 1,200", "1200")[1] is True
    assert score_sample("gsm8k", "The answer is 13", "12")[1] is False
