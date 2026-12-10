"""harness/fanin_runner.py on a tiny random-weight CPU model: the real fan-in pipeline, real donor pools, real logs."""

import functools
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, TemplateTokenizer  # noqa: E402
from harness import condition_runner as runner  # noqa: E402
from harness import fanin_runner  # noqa: E402
from harness.arm_parity import force_stop_at_step, make_tiny_model  # noqa: E402
from harness.condition_plan import make_plan  # noqa: E402
from lakv.pool_fingerprint import PoolFingerprintError  # noqa: E402
from lakv.protocol import resolve_switches  # noqa: E402

BUDGET = 8
DONOR_START = 4
DONOR_COUNT = 4


def sample(index, extra=0):
    """HotpotQA-shaped, with ten passages. Every question has the same length unless `extra` makes it longer."""
    passages = [f"[T{index}{i}] Alpha {index} text number {i} of the set." + "x" * extra for i in range(10)]
    return {"question": f"Where does Beta {index} live?", "answer": "Paris", "passages": passages}


@pytest.fixture
def context(tmp_path):
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    force_stop_at_step(model, STOP_IDS["qwen"][0], 6)
    return runner.RunContext(model=model, tokenizer=TemplateTokenizer("qwen"), data=[sample(i) for i in range(8)],
                             device="cpu", log_root=tmp_path / "logs", pool_root=tmp_path / "pools",
                             donor_start=DONOR_START, donor_count=DONOR_COUNT)


def params(**changes):
    base = {"model": "org/tiny", "dataset": "hotpotqa", "layout": "fanin", "relay": "cache", "arm": "real",
            "prompt_template": "v2_neutral_b", "max_new_tokens": BUDGET, "few_shot": 0}
    base.update(changes)
    return base


def run_results(context, question_ids, seed=0, **changes):
    condition = params(**changes)
    return fanin_runner.run_fanin_plan(make_plan(condition), condition, question_ids, seed, context)


def logged_rows(context, seed=0, **changes):
    plan = make_plan(params(**changes))
    return runner.read_log(runner.condition_log_path(plan, seed, context.log_root))


V2 = resolve_switches("v2", {"d4_wording": "b1"})


# ── fanin_config ────────────────────────────────────────────────────────────


def test_fanin_config_gives_every_agent_the_plans_budget_and_the_arms_audit():
    plan = make_plan(params(arm="one_child_none_c0", max_new_tokens=192))
    config = fanin_runner.fanin_config(plan, V2, 7, None)
    assert (config.child_max_new_tokens, config.aggregator_max_new_tokens) == (192, 192)
    assert (config.causal_audit_mode, config.causal_audit_child_idx) == ("dropped", 0)
    assert config.audit_donor_seed == 7 and config.switches == V2 and config.n_children == 2
    assert config.return_channel == "kv" and config.reverse_child_merge_order is False


def test_fanin_config_carries_the_text_channel_and_the_merge_order():
    assert fanin_runner.fanin_config(make_plan(params(relay="text")), V2, 0, None).return_channel == "text"
    reversed_plan = make_plan(params(arm="reverse_merge"))
    assert fanin_runner.fanin_config(reversed_plan, V2, 0, None).reverse_child_merge_order is True


# ── limit flags ─────────────────────────────────────────────────────────────


def test_fanin_limit_flags_mark_an_agent_that_used_its_budget_without_a_stop_token():
    agents = [{"gen_ids": [5, 6, 7], "max_new_tokens": 3}, {"gen_ids": [5, 6, 301], "max_new_tokens": 3},
              {"gen_ids": [5], "max_new_tokens": 3}]
    flags = fanin_runner.fanin_limit_flags(agents, {301})
    assert flags == {"hit_limit_agent0": True, "hit_limit_agent1": False, "hit_limit_agent2": False}


def test_fanin_limit_flags_are_none_for_agents_that_did_not_run():
    assert fanin_runner.fanin_limit_flags([], {301}) == {key: None for key in runner.LIMIT_KEYS}
    flags = fanin_runner.fanin_limit_flags([{"gen_ids": [], "max_new_tokens": 3}], {301})
    assert flags == {"hit_limit_agent0": False, "hit_limit_agent1": None, "hit_limit_agent2": None}


# ── running and logging ─────────────────────────────────────────────────────


@pytest.mark.parametrize("changes", [
    {}, {"relay": "text"}, {"arm": "none"}, {"arm": "zeroed"}, {"arm": "random"}, {"arm": "reverse_merge"},
    {"arm": "one_child_none_c0"}, {"arm": "one_child_none_c1"},
], ids=str)
def test_every_arm_that_needs_no_donor_runs_and_logs_every_agents_exact_prompt(context, changes):
    results = run_results(context, [2, 0], **changes)
    rows = logged_rows(context, **changes)
    assert [row["qid"] for row in rows] == [2, 0]
    assert [row["score"] for row in rows] == [result["score"] for result in results]
    for row in rows:
        assert row["seed"] == 0 and row["model"] == "org/tiny" and row["params"] == params(**changes)
        assert row["switches"]["fix_d3"] and row["switches"]["fix_d4"] and row["switches"]["d4_wording"] == "b1"
        assert row["generation"]["repetition_penalty"] == 1.05 and row["protocol"] == "v2"
        assert [agent["role"] for agent in row["agents"]] == ["child", "child", "aggregator"]
        for agent in row["agents"]:
            assert agent["prompt"] and agent["prompt_ids"] and agent["max_new_tokens"] == BUDGET
        assert row["skip_reason"] is None and set(row) >= set(runner.LIMIT_KEYS)
    assert set(result["score"] for result in results) <= {0, 1}


def test_the_logged_aggregator_prompt_is_the_neutral_one_in_the_none_arm(context):
    run_results(context, [0], arm="none")
    aggregator = logged_rows(context, arm="none")[0]["agents"][2]
    assert "may or may not include findings" in aggregator["prompt"]
    assert "You have findings from multiple" not in aggregator["prompt"]
    assert aggregator["relayed_cache_len"] == 0


def test_a_token_limit_is_logged_for_the_agent_that_hit_it(context):
    run_results(context, [0], max_new_tokens=3)
    row = logged_rows(context, max_new_tokens=3)[0]
    assert [row[key] for key in runner.LIMIT_KEYS] == [True, True, True]


def test_questions_run_in_any_order_with_the_same_result_for_each(context):
    first = run_results(context, [0, 1, 2], arm="random")
    second = run_results(context, [2, 1, 0], arm="random")
    assert first == list(reversed(second))


# ── donors ──────────────────────────────────────────────────────────────────


def test_build_donor_sources_is_empty_for_arms_that_need_no_donor(context):
    plan = make_plan(params(arm="zeroed"))
    assert fanin_runner.build_donor_sources(plan, V2, [0], 0, context) == {}


def test_build_donor_sources_refuses_a_scored_question_that_is_a_donor(context):
    plan = make_plan(params(arm="wrong"))
    with pytest.raises(ValueError, match="donor questions"):
        fanin_runner.build_donor_sources(plan, V2, [0, DONOR_START], 0, context)


@pytest.mark.parametrize("arm", ["wrong", "one_child_wrong_c0", "one_child_wrong_c1", "shift_control"])
def test_donor_arms_run_with_an_on_demand_pool_and_every_rebuild_matches_its_checksum(context, arm):
    run_results(context, [0, 1], arm=arm)
    rows = logged_rows(context, arm=arm)
    assert len(rows) == 2 and all(row["skip_reason"] is None for row in rows)
    for row in rows:
        assert row["audit_logs"] and row["donor_rebuilds"]
        assert all(rebuild["checksum_matches"] for rebuild in row["donor_rebuilds"])
        assert all(log["donor_question_key"] for log in row["audit_logs"])


def test_wrong_arm_draws_the_same_donors_whatever_the_chunking(context):
    run_results(context, [0, 1, 2], arm="wrong")
    whole = {row["qid"]: [log["donor_question_key"] for log in row["audit_logs"]]
             for row in logged_rows(context, arm="wrong")}
    for log_file in (context.log_root).rglob("*.jsonl"):
        log_file.unlink()
    run_results(context, [2], arm="wrong")
    run_results(context, [0, 1], arm="wrong")
    chunked = {row["qid"]: [log["donor_question_key"] for log in row["audit_logs"]]
               for row in logged_rows(context, arm="wrong")}
    assert chunked == whole


def test_a_complete_pool_is_reused_and_a_pool_for_another_setup_is_refused(context):
    plan = make_plan(params(arm="wrong"))
    first = fanin_runner.open_or_build_pool(plan, V2, 0, context)
    marker = first.dir / "fingerprint.json"
    stamp = marker.stat().st_mtime_ns
    again = fanin_runner.open_or_build_pool(plan, V2, 0, context)
    assert again.dir == first.dir and marker.stat().st_mtime_ns == stamp
    context.model.config._name_or_path = "org/other"
    with pytest.raises(PoolFingerprintError):
        fanin_runner.open_or_build_pool(plan, V2, 0, context)


def test_a_question_with_no_donor_within_five_percent_is_skipped_not_scored_wrong(context):
    context.data[1] = sample(1, extra=60)   # every passage 60 characters longer: far outside the window
    run_results(context, [0, 1], arm="wrong")
    skipped, scored = logged_rows(context, arm="wrong")[1], logged_rows(context, arm="wrong")[0]
    assert skipped["score"] is None and skipped["skip_reason"].startswith("no donor")
    assert [skipped[key] for key in runner.LIMIT_KEYS] == [None, None, None]
    assert scored["score"] in (0, 1)


def test_stored_pools_work_the_same_way(context):
    context.pool_kind = "stored"
    run_results(context, [0], arm="wrong")
    row = logged_rows(context, arm="wrong")[0]
    assert row["skip_reason"] is None and row["donor_rebuilds"] == []


def test_delete_donor_pools_removes_the_fanin_pool(context):
    run_results(context, [0], arm="wrong")
    pool_dir = runner.donor_pool_dir(make_plan(params(arm="wrong")), context.pool_root, "on_demand")
    index_file = pool_dir / "fanin" / "length_matched" / "index.json"
    assert index_file.exists()
    freed = runner.delete_donor_pools(params(arm="wrong"), context.pool_root)
    assert freed > 0 and not index_file.exists()


# ── dispatch from the chain runner ──────────────────────────────────────────


def test_run_on_real_harness_sends_a_fanin_condition_to_the_fanin_runner(context, monkeypatch):
    monkeypatch.setattr(runner, "load_model_once", lambda name: (context.model, context.tokenizer))
    monkeypatch.setattr(fanin_runner, "load_fanin_data", lambda *args: context.data)
    monkeypatch.setattr(runner, "RunContext", functools.partial(
        runner.RunContext, device="cpu", log_root=context.log_root, pool_root=context.pool_root,
        donor_start=DONOR_START, donor_count=DONOR_COUNT))
    results = runner.run_on_real_harness(params(arm="none"), [0], 0)
    assert len(results) == 1 and set(results[0]) == {"score", *runner.LIMIT_KEYS}
    assert logged_rows(context, arm="none")[0]["config"] == "fanin_cache_none"


# ── fanin_text_ids ──────────────────────────────────────────────────────────


def test_fanin_text_ids_streams_the_children_the_real_arm_logged_and_needs_the_real_arm_first(context):
    with pytest.raises(RuntimeError, match="run the real arm first"):
        run_results(context, [0, 1], arm="fanin_text_ids")
    run_results(context, [0, 1], arm="real")
    results = run_results(context, [0, 1], arm="fanin_text_ids")
    real = {row["qid"]: row for row in logged_rows(context, arm="real")}
    for row in logged_rows(context, arm="fanin_text_ids"):
        assert row["agents"][0] == real[row["qid"]]["agents"][0] and row["agents"][1] == real[row["qid"]]["agents"][1]
        assert row["agents"][2]["relayed_cache_len"] == 0
        assert len(row["agents"][2]["prompt_ids"]) > len(real[row["qid"]]["agents"][2]["prompt_ids"])
    assert len(results) == 2
