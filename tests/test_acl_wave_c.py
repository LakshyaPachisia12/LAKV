"""Wave C (RESULTS_LOG.md R-065): GSM8K B1 and zero-key arms, MMLU-Pro loader, grading, chain and fan-in. CPU only."""

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "search"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_matrix  # noqa: E402
import verify_wave_c  # noqa: E402
from arm_parity_fakes import STOP_IDS, VOCAB, RoundTripTokenizer  # noqa: E402
from harness import condition_runner as runner  # noqa: E402
from harness import fanin_runner  # noqa: E402
from harness.arm_parity import force_stop_at_step, make_tiny_model  # noqa: E402
from harness.condition_plan import make_plan  # noqa: E402
from lakv import mmlu_pro  # noqa: E402
from lakv.evaluator import score_sample  # noqa: E402
from lakv.pipeline import PROMPT_SETS, neutral_prompt_set  # noqa: E402
from lakv.protocol import ProtocolSwitches, resolve_switches  # noqa: E402
from lakv.recursive_pipeline import RecursivePipelineConfig  # noqa: E402

BUDGET = 8


def params(**changes):
    base = {"model": "org/tiny", "dataset": "mmlupro", "layout": "chain", "relay": "cache", "arm": "real",
            "prompt_template": "v2_neutral_b", "max_new_tokens": BUDGET, "few_shot": 0}
    base.update(changes)
    return base


def record(qid, n_options=10, answer_index=2):
    return {"question_id": qid, "question": f"What is item {qid}?", "options": [f"choice {qid}-{i}" for i in range(n_options)],
            "answer": mmlu_pro.LETTERS[answer_index], "answer_index": answer_index, "category": "math"}


# ── loader ──────────────────────────────────────────────────────────────────


def test_the_loader_keeps_only_ten_option_items_in_an_order_that_ignores_the_input_order():
    records = [record(i) for i in range(40)] + [record(100, n_options=4), record(101, n_options=9)]
    items = mmlu_pro.mmlu_pro_items(records)
    assert len(items) == 40 and all(len(item["options"]) == 10 for item in items)
    assert items == mmlu_pro.mmlu_pro_items(list(reversed(records)))
    assert [item["mmlu_question_id"] for item in items] != list(range(40))   # shuffled


def test_a_record_whose_letter_and_index_disagree_is_refused():
    broken = dict(record(1), answer="J")
    with pytest.raises(ValueError, match="answer"):
        mmlu_pro.mmlu_pro_items([broken])


def test_the_chain_and_the_fanin_samples_hold_the_same_question_options_and_gold():
    item = mmlu_pro.mmlu_pro_items([record(7)])[0]
    chain, fanin = mmlu_pro.chain_sample(item), mmlu_pro.structured_sample(item)
    assert chain["answer"] == fanin["answer"] == "C"
    assert fanin["question"] == "What is item 7?" and fanin["passages"][0] == "A. choice 7-0"
    assert chain["question"] == "Question: What is item 7?\n\nOptions:\n" + "\n".join(fanin["passages"])


def test_the_options_split_is_a_to_e_and_f_to_j():
    first, second = mmlu_pro.split_options(mmlu_pro.option_lines([str(i) for i in range(10)]), 2)
    assert [line[0] for line in first] == list("ABCDE") and [line[0] for line in second] == list("FGHIJ")
    with pytest.raises(ValueError):
        mmlu_pro.split_options(first + second, 3)


# ── grading ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("text, letter", [
    ("The answer is: F", "F"), ("The answer is F.", "F"), ("the answer is (J)", "J"), ("Answer: **B**", "B"),
    ("The answer is: I", "I"), ("The answer is option D.", "D"), ("So the final answer is [G].", "G"),
    ("The answer is: A. Shareholders, Diligence", "A"), ("First the answer is A. No: the answer is: C", "C"),
    ("Therefore $\\boxed{E}$", "E"), ("\\boxed{\\text{H}}", "H"), ("Reasoning...\nB", "B"), ("Reasoning...\n(C).", "C"),
    ("Reasoning...\nD) some text", "D"),
    ("The answer is a combination of both", None), ("The answer is: Insufficient data", None), ("The answer is: K", None),
    ("I think it could be many things", None), ("Option B looks right but I am not sure", None), ("", None), (None, None),
])
def test_only_a_standalone_capital_a_to_j_is_an_answer(text, letter):
    assert mmlu_pro.extract_option_letter(text) == letter


def test_mmlupro_is_scored_by_exact_letter():
    assert score_sample("mmlupro", "The answer is: F", "F") == ("F", True, 1.0)
    assert score_sample("mmlupro", "The answer is: E", "F") == ("E", False, 0.0)
    assert score_sample("mmlupro", "no idea", "F") == (None, False, 0.0)


@pytest.mark.parametrize("gold", ["2,125", "114,200", "1,450,000"])
def test_a_gsm8k_gold_with_thousands_separators_can_be_matched(gold):
    assert score_sample("gsm8k", f"The answer is {gold}", gold)[1] is True
    assert score_sample("gsm8k", f"The answer is {gold.replace(',', '')}", gold)[1] is True
    assert score_sample("gsm8k", "The answer is 7", gold)[1] is False


# ── plans and prompts ───────────────────────────────────────────────────────


@pytest.mark.parametrize("dataset", ["gsm8k", "mmlupro"])
@pytest.mark.parametrize("changes, config", [
    ({"content_matched": True}, "A"), ({"content_matched": True, "relay": "text"}, "A_text"),
    ({"content_matched": True, "arm": "wrong"}, "A_audit_length_matched"),
    ({"content_matched": True, "arm": "wrong", "relay": "text"}, "A_text_audit_length_matched"),
    ({"frac_zeroed": 0.1}, "A_audit_real_fill10"),
    ({"frac_zeroed": 0.1, "mask_damaged": True}, "A_audit_real_fill10_maskzero"),
    ({}, "A"), ({"arm": "none"}, "A_audit_dropped"),
])
def test_without_passages_the_chain_configs_are_built_on_a(dataset, changes, config):
    plan = make_plan(params(dataset=dataset, **changes))
    assert (plan.dataset, plan.config_name) == (dataset, config)
    assert plan.b1 == bool(changes.get("content_matched"))


def test_hotpotqa_keeps_its_no_passage_configs():
    assert make_plan(params(dataset="hotpotqa", content_matched=True, relay="text")).config_name == "A_nopass_text"
    assert make_plan(params(dataset="hotpotqa", frac_zeroed=0.1)).config_name == "A_nopass_audit_real_fill10"


@pytest.mark.parametrize("changes", [{"layout": "delegation"}, {"layout": "delegation_v2"},
                                     {"layout": "fanin", "n_children": 3}, {"hidden_gold": 1}])
def test_what_mmlupro_does_not_have_is_refused(changes):
    with pytest.raises(NotImplementedError):
        make_plan(params(**changes))


@pytest.mark.parametrize("wording", ["neutral", "b1", "b1_explicit"])
def test_mmlupro_prompts_ask_for_a_letter_from_a_to_j_and_claim_nothing_about_the_context(wording):
    chain = neutral_prompt_set("mmlupro", wording)
    assert len(chain) == 3 and "A to J" in chain[2] and "may or may not include earlier" in chain[2]
    aggregator = mmlu_pro.options_aggregator_prompt(wording)
    assert "A to J" in aggregator and "may or may not include findings" in aggregator
    assert "passage" not in (" ".join(chain) + aggregator + mmlu_pro.CHILD_OPTIONS_SYSTEM_PROMPT).lower()
    assert "mmlupro" in PROMPT_SETS


def test_the_options_task_needs_the_neutral_aggregator_prompt():
    with pytest.raises(ValueError, match="fix_d4"):
        RecursivePipelineConfig(task="options", switches=ProtocolSwitches())
    with pytest.raises(ValueError, match="task"):
        RecursivePipelineConfig(task="images")


def test_only_mmlupro_changes_the_fanin_task_and_child_prompt():
    switches = resolve_switches("v2", {"d4_wording": "b1"})
    hotpot = fanin_runner.fanin_config(make_plan(params(dataset="hotpotqa", layout="fanin")), switches, 0, None)
    options = fanin_runner.fanin_config(make_plan(params(layout="fanin")), switches, 0, None)
    assert hotpot.task == "passages" and options.task == "options"
    assert options.child_system_prompt == mmlu_pro.CHILD_OPTIONS_SYSTEM_PROMPT != hotpot.child_system_prompt


# ── the chain on a tiny model ───────────────────────────────────────────────


def make_context(tmp_path, samples):
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    force_stop_at_step(model, STOP_IDS["qwen"][0], 6)
    return runner.RunContext(model=model, tokenizer=RoundTripTokenizer("qwen"), data=samples, device="cpu",
                             log_root=tmp_path / "logs", pool_root=tmp_path / "pools", donor_start=4, donor_count=4)


def chain_data(dataset):
    if dataset == "gsm8k":
        return [{"question": f"Janet has {i} apples and buys 4 more. How many apples now?", "answer": str(i + 4)}
                for i in range(8)]
    return [mmlu_pro.chain_sample(item) for item in mmlu_pro.mmlu_pro_items([record(i) for i in range(8)])]


def run_chain(context, **changes):
    condition = params(**changes)
    plan = make_plan(condition)
    runner.run_plan(plan, condition, [0, 1], 0, context)
    return runner.read_log(runner.condition_log_path(plan, 0, context.log_root))


@pytest.mark.parametrize("dataset", ["gsm8k", "mmlupro"])
def test_the_four_content_matched_arms_run_and_the_wrong_arms_share_donors(tmp_path, dataset):
    context = make_context(tmp_path, chain_data(dataset))
    rows = {}
    for arm, relay in (("real", "cache"), ("real", "text"), ("wrong", "cache"), ("wrong", "text")):
        rows[(arm, relay)] = run_chain(context, dataset=dataset, arm=arm, relay=relay, content_matched=True)
    for key, arm_rows in rows.items():
        assert len(arm_rows) == 2, key
        for row in arm_rows:
            assert row["skip_reason"] is None or row["skip_reason"].startswith("no donor"), (key, row["skip_reason"])
    for row in rows[("real", "cache")]:
        assert row["skip_reason"] is None and sorted(map(int, row["b1_relay"])) == [1, 2]
        assert all(row["question"] in agent["prompt"] for agent in row["agents"])
    for cache_row, text_row in zip(rows[("wrong", "cache")], rows[("wrong", "text")]):
        assert cache_row["b1_donor"] == text_row["b1_donor"]


@pytest.mark.parametrize("masked", [False, True])
def test_the_zero_key_arms_damage_the_gsm8k_cache(tmp_path, masked):
    context = make_context(tmp_path, chain_data("gsm8k"))
    rows = run_chain(context, dataset="gsm8k", frac_zeroed=0.1, mask_damaged=masked)
    assert all(row["skip_reason"] is None and row["audit_logs"] for row in rows)


# ── the fan-in on a tiny model ──────────────────────────────────────────────


FANIN_ARMS = (("real", "cache"), ("merge_concat", "cache"), ("merge_right_aligned", "cache"), ("real", "text"),
              ("none", "cache"))


@pytest.fixture(scope="module")
def fanin_rows(tmp_path_factory):
    items = mmlu_pro.mmlu_pro_items([record(i) for i in range(8)])
    context = make_context(tmp_path_factory.mktemp("wave_c_fanin"), [mmlu_pro.structured_sample(i) for i in items])
    rows = {}
    for arm, relay in FANIN_ARMS:
        condition = params(layout="fanin", arm=arm, relay=relay)
        plan = make_plan(condition)
        fanin_runner.run_fanin_plan(plan, condition, [0, 1], 0, context)
        rows[(arm, relay)] = runner.read_log(runner.condition_log_path(plan, 0, context.log_root))
    return rows


def test_every_fanin_arm_runs_on_mmlupro(fanin_rows):
    for key, rows in fanin_rows.items():
        assert len(rows) == 2 and all(row["skip_reason"] is None and row["score"] in (0, 1) for row in rows), key


def test_child_0_reads_a_to_e_child_1_reads_f_to_j_and_the_aggregator_reads_neither(fanin_rows):
    for row in fanin_rows[("real", "cache")]:
        child0, child1, aggregator = (agent["prompt"] for agent in row["agents"])
        assert "Options:\nA. " in child0 and "\nE. " in child0 and "\nF. " not in child0
        assert "Options:\nF. " in child1 and "\nJ. " in child1 and "\nA. " not in child1
        assert row["question"] in child0 and row["question"] in child1 and row["question"] in aggregator
        assert "Options:" not in aggregator and "lettered A to J" in aggregator
        assert "Passages:" not in child0 + child1 + aggregator


def test_merge_concat_replays_the_real_arm_exactly(fanin_rows):
    for real, concat in zip(fanin_rows[("real", "cache")], fanin_rows[("merge_concat", "cache")]):
        assert real["agents"][-1]["gen_ids"] == concat["agents"][-1]["gen_ids"]


# ── matrix cells and the queue's verifier ───────────────────────────────────


def matrix():
    return yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text(encoding="utf-8"))


def cells():
    return {c["id"]: c for c in matrix()["cells"]}


@pytest.mark.parametrize("dataset", ["gsm8k", "mmlupro"])
@pytest.mark.parametrize("model", ["qwen25", "qwen3_8b"])
def test_the_registered_b1_cells(dataset, model):
    cell = cells()[f"b1_{dataset}_{model}_n300"]
    assert cell["arms"] == ["real", "real@text", "wrong", "wrong@text"] and cell["n"] == 300 and cell["optional"]
    assert cell["overrides"] == {"content_matched": True, "max_new_tokens": 512}


@pytest.mark.parametrize("model", ["qwen25", "qwen3_8b"])
def test_the_registered_fanin_and_zero_key_cells(model):
    fanin = cells()[f"p2_fanin_mmlupro_{model}_n300"]
    assert fanin["arms"] == ["real", "merge_right_aligned", "real@text", "none"] and fanin["n"] == 300
    intact, zeroed, masked = (cells()[f"c1_gsm8k_{kind}_{model}_n100"] for kind in ("intact", "zeroed10", "masked10"))
    assert intact["n"] == zeroed["n"] == masked["n"] == 100 and intact["arms"] == ["real", "none"]
    assert zeroed["overrides"] == {"frac_zeroed": 0.1, "max_new_tokens": 512}
    assert masked["overrides"] == {"frac_zeroed": 0.1, "mask_damaged": True, "max_new_tokens": 512}


def test_every_wave_c_arm_can_run_with_the_frozen_settings():
    chosen = [c for c in cells().values() if c["id"].startswith(("wavec_", "b1_gsm8k", "b1_mmlupro", "c1_gsm8k",
                                                                 "p2_fanin_mmlupro"))]
    assert len(chosen) == 5 + 4 + 6 + 2 + 2 + 2   # + R-089 Mistral GSM8K smoke and full cell + R-099 Llama GSM8K and MMLU-Pro cells
    for cell in chosen:
        model_name = matrix()["models"][cell["model"]]["name"]
        for arm in cell["arms"]:
            assert make_plan(verify_wave_c.arm_params(cell, model_name, arm)).max_new_tokens == 512


def test_the_smoke_cells_use_questions_outside_the_scored_and_donor_ranges():
    for cell_id in verify_wave_c.SMOKE_CELLS:
        assert run_matrix.cell_question_ids(cells()[cell_id]) == list(range(400, 410))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.mark.parametrize("skip_reason, passes", [("no donor: hop 1", True), ("out of memory", False)])
def test_a_wrong_arm_may_miss_a_donor_but_nothing_else(tmp_path, skip_reason, passes):
    cell, model_name = verify_wave_c.load_cell("b1_gsm8k_qwen25_n300")
    for arm in cell["arms"]:
        rows = [{"qid": q, "correct": None if arm == "wrong" and q == 5 else 1} for q in range(300)]
        write_rows(tmp_path / "results" / "matrix" / cell["id"] / (arm.replace("@", "_") + ".jsonl"), rows)
    plan = make_plan(verify_wave_c.arm_params(cell, model_name, "wrong"))
    write_rows(runner.condition_log_path(plan, 0, tmp_path / "logs" / "run_condition"),
               [{"qid": 5, "skip_reason": skip_reason}])
    verify_wave_c.failures.clear()
    verify_wave_c.verify_cell(cell["id"], root=tmp_path)
    assert (not verify_wave_c.failures) == passes
    verify_wave_c.failures.clear()


def test_an_unscored_real_row_fails_the_cell(tmp_path):
    cell, _model = verify_wave_c.load_cell("c1_gsm8k_zeroed10_qwen25_n100")
    write_rows(tmp_path / "results" / "matrix" / cell["id"] / "real.jsonl",
               [{"qid": q, "correct": None if q == 3 else 0} for q in range(100)])
    verify_wave_c.failures.clear()
    verify_wave_c.verify_cell(cell["id"], root=tmp_path)
    assert verify_wave_c.failures
    verify_wave_c.failures.clear()
