"""R-081: the content-matched text control (fanin_text_ids) at K = 3 and 4, its cells, gate, queue steps and analysis.

CPU only (tiny model). The K = 2 stream is covered in test_fanin_v2.py; these tests check that nothing in the stream assumes
two children, and that a question with fewer children than K never streams the real aggregator's record (R-079).
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_fanin_v2 import cache_length, make_pipe, passages, question, saved_children  # noqa: E402
from harness.fanin_runner import saved_child_records  # noqa: E402
from lakv.protocol import relayed_turn_ids  # noqa: E402

import verify_followups as vf  # noqa: E402
import verify_acl_queue as vaq  # noqa: E402


def four_children(pipe, index=0, k=4):
    turns = [pipe._run_child_v2(question(index), passages(index)[i::k]) for i in range(k)]
    merged = pipe.merge_child_kv([turn.kv for turn in turns], rope_theta=pipe._get_rope_theta())
    return turns, merged


# ── the stream at K > 2 ─────────────────────────────────────────────────────


@pytest.mark.parametrize("style", ["qwen", "mistral"])
@pytest.mark.parametrize("k", [3, 4])
def test_stream_ids_hold_every_child_in_order_then_the_aggregator_prompt(style, k):
    pipe = make_pipe(style, n_children=k)
    turns, merged = four_children(pipe, k=k)
    whole, prompt = pipe.stream_ids(question(0), saved_children(turns))
    _decoded, cache_arm_prompt = pipe._aggregate_v2(question(0), merged, [t.text for t in turns])
    expected = []
    for turn in turns:
        expected += relayed_turn_ids(turn.prompt_ids, turn.gen_ids, pipe._eos_ids, pipe.tokenizer.eos_token_id)
    assert whole[0].tolist() == expected + cache_arm_prompt[0].tolist()
    assert prompt[0].tolist() == cache_arm_prompt[0].tolist()
    # the child part is exactly as long as the K-child merged cache it stands for
    assert whole.shape[1] - prompt.shape[1] == cache_length(merged)


def test_run_from_stream_with_four_children_logs_four_children_and_the_aggregator():
    pipe = make_pipe(n_children=4)
    turns, _merged = four_children(pipe)
    children = saved_children(turns)
    whole, _prompt = pipe.stream_ids(question(0), children)
    result = pipe.run_from_stream(question(0), children)
    assert result.agents[:4] == children
    assert result.agents[4]["role"] == "aggregator" and result.agents[4]["prompt_ids"] == whole[0].tolist()
    assert len(result.agents) == 5


def test_a_two_child_question_at_k4_streams_only_its_two_children():
    pipe = make_pipe(n_children=4)
    turns, _merged = four_children(pipe, k=2)
    children = saved_children(turns)
    aggregator = {"agent": 2, "role": "aggregator", "prompt_ids": [1, 2, 3], "gen_ids": [4, 5], "output": "x"}
    picked = saved_child_records(children + [aggregator], 4)
    assert picked == children
    whole, prompt = pipe.stream_ids(question(0), picked)
    expected = []
    for turn in turns:
        expected += relayed_turn_ids(turn.prompt_ids, turn.gen_ids, pipe._eos_ids, pipe.tokenizer.eos_token_id)
    assert whole[0].tolist()[: len(expected)] == expected
    assert whole.shape[1] == len(expected) + prompt.shape[1]


# ── the cells ───────────────────────────────────────────────────────────────

CTM = {
    "ctm_k2_qwen25_n300": ("qwen25", 2, 300, None), "ctm_k2_qwen3_8b_n300": ("qwen3_8b", 2, 300, None),
    "ctm_k2_mistral_n300": ("mistral", 2, 300, None),
    "ctm_k3_qwen25_n100": ("qwen25", 3, 100, None), "ctm_k3_qwen3_8b_n100": ("qwen3_8b", 3, 100, None),
    "ctm_k3_mistral_n100": ("mistral", 3, 100, None),
    "ctm_k4_qwen25_n400": ("qwen25", 4, 400, [0, 399]), "ctm_k4_qwen3_8b_n400": ("qwen3_8b", 4, 400, [0, 399]),
    "ctm_k4_mistral_n100": ("mistral", 4, 100, None),
}


def test_ctm_cells_run_only_the_stream_arm_on_the_planned_questions():
    cells = vaq.matrix_cells()
    for cell_id, (model, k, n, qid_range) in CTM.items():
        cell = cells[cell_id]
        assert cell["model"] == model and cell["layout"] == "fanin" and cell["dataset"] == "hotpotqa"
        assert cell["arms"] == ["fanin_text_ids"]
        assert cell["n"] == n and cell.get("qid_range") == qid_range and "offset" not in cell
        assert cell.get("overrides", {}).get("n_children", 2) == k


def test_wave_a_fix_cells_rerun_the_two_child_questions_with_the_merge_arms():
    cells = vaq.matrix_cells()
    for qid in (239, 276):
        cell = cells[f"fix2c_wavea_k4_qwen25_q{qid}"]
        assert cell["qid_range"] == [qid, qid] and cell["n"] == 1
        assert cell["arms"] == ["merge_concat", "merge_right_aligned"]
        assert cell["overrides"]["n_children"] == 4 and cell["model"] == "qwen25"


LOGS = ROOT / "logs" / "run_condition"
REAL_LOGS = {"qwen25": ("Qwen2.5-7B-Instruct_0311af", "b1_explicit_tok448"), "qwen3_8b": ("Qwen3-8B_a82fd5", "b1_tok128"),
             "mistral": ("Mistral-7B-Instruct-v0.3_32191a", "b1_tok128")}


@pytest.mark.skipif(not LOGS.exists(), reason="no local per-question logs")
@pytest.mark.parametrize("cell_id", sorted(CTM))
def test_every_ctm_question_has_saved_children(cell_id):
    model, k, n, qid_range = CTM[cell_id]
    folder, tag = REAL_LOGS[model]
    suffix = "" if k == 2 else f"_k{k}"
    path = LOGS / folder / f"hotpotqa_fanin_cache_real_{tag}{suffix}_seed0.jsonl"
    if not path.exists():
        pytest.skip(f"{path.name} is not in this checkout")
    rows = vf.last_rows(path)
    qids = range(qid_range[0], qid_range[1] + 1) if qid_range else range(n)
    lacking = [q for q in qids if q not in rows or rows[q].get("skip_reason") is not None]
    assert not lacking, f"{cell_id}: no usable children for questions {lacking[:5]}"


# ── the gate ────────────────────────────────────────────────────────────────


def write_log(path, gen_ids_by_qid, score=1):
    with open(path, "w", encoding="utf-8") as f:
        for qid, gen_ids in gen_ids_by_qid.items():
            f.write(json.dumps({"qid": qid, "score": score, "agents": [{"role": "child"},
                                                                     {"role": "aggregator", "gen_ids": gen_ids}]}) + "\n")


def run_gate(new, old, qids):
    vaq.failures.clear()
    vf.stream_gate(new, old, qids=qids)
    return list(vaq.failures)


def test_stream_gate_passes_on_identical_tokens_and_uses_the_last_row(tmp_path):
    old, new = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    write_log(old, {0: [5, 6], 1: [7]})
    write_log(new, {0: [9], 1: [7]})
    with open(new, "a", encoding="utf-8") as f:   # a resumed run logged question 0 again; the last row wins
        f.write(json.dumps({"qid": 0, "score": 1, "agents": [{"role": "aggregator", "gen_ids": [5, 6]}]}) + "\n")
    assert run_gate(new, old, range(2)) == []


def test_stream_gate_fails_on_one_changed_token_a_changed_score_or_a_missing_question(tmp_path):
    old = tmp_path / "old.jsonl"
    write_log(old, {0: [5, 6], 1: [7]})
    changed = tmp_path / "changed.jsonl"
    write_log(changed, {0: [5, 8], 1: [7]})
    assert run_gate(changed, old, range(2))
    rescored = tmp_path / "rescored.jsonl"
    write_log(rescored, {0: [5, 6], 1: [7]}, score=0)
    assert run_gate(rescored, old, range(2))
    short = tmp_path / "short.jsonl"
    write_log(short, {0: [5, 6]})
    assert run_gate(short, old, range(2))


@pytest.mark.skipif(not vf.STREAM_REFERENCE.exists(), reason="audit_checks reference log not present")
def test_stream_gate_reference_has_the_hundred_questions():
    rows = vf.last_rows(vf.STREAM_REFERENCE)
    assert all(q in rows and vf.aggregator_ids(rows[q]) for q in range(100))


# ── the queue and the analysis ──────────────────────────────────────────────


def test_queue_runs_every_r081_cell_and_gates_on_the_stream_reproduction():
    text = (ROOT / "scripts" / "run_followups2.ps1").read_text(encoding="utf-8")
    for cell_id in list(CTM) + ["fix2c_wavea_k4_qwen25_q239", "fix2c_wavea_k4_qwen25_q276"]:
        assert f"'{cell_id}'" in text, cell_id
    assert "'stream_gate'" in text
    assert "$GateGuards = @{ 7 = 8 }" in text


def test_analysis_joins_question_ranges_and_reports_a_missing_arm():
    import analyze_followups2 as a
    first = {arm: {0: 1} for arm in a.REF_ARMS}
    rest = {arm: {100: 0} for arm in a.REF_ARMS}
    joined = a.merge_dicts([first, rest])
    assert all(joined[arm] == {0: 1, 100: 0} for arm in a.REF_ARMS)
    rest["real@text"] = None
    assert a.merge_dicts([first, rest])["real@text"] is None
    assert set(a.CTM_CELLS.values()) == set(CTM)
