"""R-077 to R-079 (pre-registered 2026-12-17): KIVI value fixes, merge_reencode replays on imported children, the two-child
loader fix and its rerun cells, qid_range. CPU only."""

import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))

from harness.fanin_arms import KIVI_MODE, MERGE_ABLATE_ARMS, fanin_arm  # noqa: E402
from harness.fanin_runner import saved_child_records  # noqa: E402
from lakv.kv_compressor import KVCompressor  # noqa: E402
from lakv.recursive_pipeline import half_bytes, quantize_child_kv  # noqa: E402
from test_fanin_v2 import make_pipe, passages, question  # noqa: E402

import import_saved_children as imp  # noqa: E402
import run_matrix  # noqa: E402

K4V8 = KIVI_MODE + "|uniform_int8"


def random_kv(length, n_layers=2, heads=4, dim=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple((torch.randn(1, heads, length, dim, generator=g), torch.randn(1, heads, length, dim, generator=g))
                 for _ in range(n_layers))


def cells():
    with open(ROOT / "configs" / "matrix.yaml", encoding="utf-8") as f:
        return {c["id"]: c for c in yaml.safe_load(f)["cells"]}


# ---- quantizers -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["uniform_int8", KIVI_MODE, "uniform_int4_kivi_full"])
def test_the_two_halves_add_up_to_the_whole_message(mode):
    message = KVCompressor(mode).compress(random_kv(40))
    assert half_bytes(message, "k") + half_bytes(message, "v") == message.compressed_bytes


def test_mixed_mode_takes_keys_from_the_first_and_values_from_the_second():
    kv = random_kv(40)
    kivi, _, _ = quantize_child_kv(kv, KIVI_MODE)
    int8, _, _ = quantize_child_kv(kv, "uniform_int8")
    mixed, original, compressed = quantize_child_kv(kv, K4V8)
    for (mk, mv), (kk, _), (_, iv) in zip(mixed, kivi, int8):
        assert torch.equal(mk, kk) and torch.equal(mv, iv)
    k_msg, v_msg = KVCompressor(KIVI_MODE).compress(kv), KVCompressor("uniform_int8").compress(kv)
    assert original == k_msg.original_bytes
    assert compressed == half_bytes(k_msg, "k") + half_bytes(v_msg, "v")
    # 4-bit keys + 8-bit values sit between the two uniform schemes
    assert KVCompressor(KIVI_MODE).compress(kv).compressed_bytes < compressed < v_msg.compressed_bytes


def test_mixed_mode_values_are_closer_than_4_bit_values():
    kv = random_kv(64)
    kivi, _, _ = quantize_child_kv(kv, KIVI_MODE)
    mixed, _, _ = quantize_child_kv(kv, K4V8)
    err = lambda restored: max((rv - v).abs().max().item() for (_, v), (_, rv) in zip(kv, restored))  # noqa: E731
    assert err(mixed) < err(kivi) / 4


@pytest.mark.parametrize("bad", [KIVI_MODE + "|", "|uniform_int8", K4V8 + ":k_only", K4V8 + "|uniform_int8"])
def test_a_malformed_mixed_mode_is_refused(bad):
    with pytest.raises(ValueError):
        quantize_child_kv(random_kv(8), bad)


def test_the_value_fix_arms_right_align_with_their_compression():
    assert MERGE_ABLATE_ARMS["merge_right_aligned_kivi_full"] == "uniform_int4_kivi_full"
    assert MERGE_ABLATE_ARMS["merge_right_aligned_k4v8"] == K4V8
    for arm in ("merge_right_aligned_kivi_full", "merge_right_aligned_k4v8"):
        spec = fanin_arm(arm, "cache")
        assert (spec.merge, spec.compression) == ("right_aligned", MERGE_ABLATE_ARMS[arm])
        assert spec.uses_saved_children


def test_the_pipeline_runs_a_mixed_mode_merge():
    pipe = make_pipe()
    real = pipe.run(question(0), passages(0))
    out = pipe.run_merge_from_saved(question(0), real.agents[:2], "right_aligned", compression=K4V8)
    log = out.audit_logs[0]
    assert log["compression"] == K4V8 and log["compressed_bytes"] < log["original_bytes"]


# ---- the two-child loader fix -----------------------------------------------------------------------------------------

def agents(*roles):
    return [{"role": r, "agent": i} for i, r in enumerate(roles)]


def test_a_two_child_row_never_hands_the_aggregator_to_the_merge():
    row = agents("child", "child", "aggregator")
    assert [a["role"] for a in saved_child_records(row, 4)] == ["child", "child"]
    assert [a["role"] for a in saved_child_records(row, 3)] == ["child", "child"]


def test_a_full_row_gives_every_child_in_order():
    row = agents("child", "child", "child", "child", "aggregator")
    assert [a["agent"] for a in saved_child_records(row, 4)] == [0, 1, 2, 3]
    assert [a["agent"] for a in saved_child_records(row, 2)] == [0, 1]


def test_records_without_a_role_count_as_children():
    assert len(saved_child_records([{"agent": 0}, {"agent": 1}], 2)) == 2


# ---- import of saved children -----------------------------------------------------------------------------------------

EXPECTED = {"model": "m", "prompt_template": "t", "max_new_tokens": 128, "n_children": 4}


def real_row(qid, roles=("child",) * 4 + ("aggregator",), **params):
    p = {"model": "m", "prompt_template": "t", "max_new_tokens": 128, "n_children": 4, "relay": "cache", "arm": "real"}
    p.update(params)
    return {"qid": qid, "config": "fanin_cache_real", "params": p, "skip_reason": None,
            "agents": [{"role": r} for r in roles]}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_import_takes_missing_questions_and_keeps_present_ones(tmp_path):
    src, dest = tmp_path / "src.jsonl", tmp_path / "dest.jsonl"
    write(src, [real_row(q) for q in range(5)] + [real_row(2, roles=("child", "child", "aggregator"))])
    write(dest, [real_row(0)])
    to_add, present, problems = imp.plan_import(src, dest, range(5), EXPECTED)
    assert present == [0] and not problems
    assert [r["qid"] for r in to_add] == [1, 2, 3, 4]
    assert len(to_add[1]["agents"]) == 3            # the last row of a qid wins; two children are allowed


@pytest.mark.parametrize("row, why", [
    (real_row(0, max_new_tokens=512), "max_new_tokens"),
    (real_row(0, arm="none"), "real cache arm"),
    ({**real_row(0), "config": "fanin_cache_merge_concat"}, "config"),
    (real_row(0, roles=("child", "aggregator")), "agent roles"),
    (real_row(0, roles=("child",) * 5 + ("aggregator",)), "agent roles"),
    (real_row(0, roles=("child",) * 4), "agent roles"),
])
def test_import_refuses_rows_from_other_settings(row, why):
    assert why in imp.check_row(row, EXPECTED, 4)


def test_import_reports_a_missing_question(tmp_path):
    src = tmp_path / "src.jsonl"
    write(src, [real_row(0)])
    _, _, problems = imp.plan_import(src, tmp_path / "none.jsonl", range(2), EXPECTED)
    assert len(problems) == 1 and "qid 1" in problems[0]


# ---- cells and qid_range ---------------------------------------------------------------------------------------------

def test_qid_range_names_its_questions_and_refuses_a_mismatch():
    assert run_matrix.cell_question_ids({"id": "x", "dataset": "hotpotqa", "n": 3, "qid_range": [10, 12]}) == [10, 11, 12]
    with pytest.raises(ValueError):
        run_matrix.cell_question_ids({"id": "x", "dataset": "hotpotqa", "n": 4, "qid_range": [10, 12]})
    with pytest.raises(ValueError):
        run_matrix.cell_question_ids({"id": "x", "dataset": "hotpotqa", "n": 3, "qid_range": [10, 12], "offset": 1})


def test_the_new_cells_hold_the_pre_registered_arms():
    c = cells()
    cell = c["reencode_k4_qwen25_q100_n300"]
    assert cell["qid_range"] == [100, 399] and cell["n"] == 300 and cell["overrides"] == {"n_children": 4}
    assert cell["arms"] == ["merge_reencode", "merge_concat"]
    for k in (3, 4):
        cell = c[f"reencode_k{k}_mistral_n100"]
        assert (cell["model"], cell["n"], cell["overrides"]) == ("mistral", 100, {"n_children": k})
        assert cell["arms"] == ["merge_reencode", "merge_concat"]
    for model in ("qwen25", "qwen3_8b"):
        cell = c[f"kivi_vfix_{model}_n300"]
        assert cell["arms"] == ["merge_right_aligned_kivi_full", "merge_right_aligned_k4v8"]
        assert cell["n"] == 300 and "overrides" not in cell and cell["model"] == c[f"kivi_fanin_{model}_n300"]["model"]
    # the question-27 cells; fix2c_wavea_* (questions 239/276, R-081) are checked in test_r081_ctm.py
    fix = [cid for cid in c if cid.startswith("fix2c_") and not cid.startswith("fix2c_wavea_")]
    assert len(fix) == 8
    for cid in fix:
        assert c[cid]["offset"] == 27 and c[cid]["n"] == 1 and c[cid]["overrides"]["n_children"] in (3, 4)
        assert set(c[cid]["arms"]) <= {"merge_concat", "merge_right_aligned", "merge_reencode"}


def test_the_r080_cell_matches_r077_questions_and_frozen_settings():
    c = cells()
    cell = c["p2_fanin_k4_qwen3_8b_q100_n300"]
    assert (cell["model"], cell["n"], cell["qid_range"]) == ("qwen3_8b", 300, [100, 399])
    assert cell["qid_range"] == c["reencode_k4_qwen25_q100_n300"]["qid_range"]
    assert cell["overrides"] == {"n_children": 4}                      # frozen 128-token cap, like p2_fanin_k4_qwen3_8b_n100
    assert cell["arms"] == ["real", "merge_concat", "merge_right_aligned", "merge_reencode", "real@text"]
    assert cell["arms"][0] == "real"                                   # the replay arms need the real arm's children first


def test_smoke_verify_accepts_a_cell(tmp_path, monkeypatch):
    import verify_followups as vf
    monkeypatch.setattr(vf.base, "verify_rows", lambda *a, **k: None)
    monkeypatch.setattr(vf, "ROOT", tmp_path)
    folder = tmp_path / "results" / "matrix_smoke" / "x"
    write(folder / "real.jsonl", [{"qid": 1, "correct": 1}, {"qid": 2, "correct": 0}])
    write(folder / "merge_concat.jsonl", [{"qid": 1, "correct": 1}, {"qid": 2, "correct": 1}])
    write(folder / "merge_right_aligned.jsonl", [{"qid": 1, "skip_reason": None}])
    vf.base.failures.clear()
    vf.smoke(2, "x")
    assert len(vf.base.failures) == 1                                  # merge_concat differs from real on question 2
