"""scripts/verify_exp1.py: the gate logic on fabricated per-arm result files (no model, no logs)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import verify_exp1 as ve  # noqa: E402

CELL = "x1_qwen25_k4_n200"


def write_arm(folder, arm, outcomes):
    path = folder / CELL
    path.mkdir(parents=True, exist_ok=True)
    (path / (arm.replace("@", "_") + ".jsonl")).write_text(
        "\n".join(json.dumps({"qid": q, "correct": v}) for q, v in outcomes.items()) + "\n", encoding="utf-8")


def populate(folder, n=200, drop=None):
    outcomes = {q: q % 2 for q in range(n)}
    for arm in ve.CELLS[CELL]["arms"]:
        write_arm(folder, arm, outcomes if arm != drop else {q: v for q, v in outcomes.items() if q < n - 5})
    return outcomes


def patch(monkeypatch, real, rate):
    monkeypatch.setattr(ve.ae, "real_outcomes", lambda root, name, k: real)
    monkeypatch.setattr(ve.ae, "token_agreement",
                        lambda root, name, k, a, b: {"n": 200, "identical": int(200 * rate), "rate": rate})


def test_a_complete_cell_with_agreeing_gates_passes(tmp_path, monkeypatch):
    real = populate(tmp_path)
    patch(monkeypatch, real, 0.99)
    assert ve.check_cell(CELL, tmp_path, 200, ve.ae.GATE_TOKEN_AGREEMENT) == []


def test_a_missing_question_in_one_arm_fails(tmp_path, monkeypatch):
    real = populate(tmp_path, drop="fanin_joint_ra")
    patch(monkeypatch, real, 0.99)
    problems = ve.check_cell(CELL, tmp_path, 200, ve.ae.GATE_TOKEN_AGREEMENT)
    assert any("fanin_joint_ra" in p and "195 scored" in p for p in problems)


def test_merge_concat_differing_from_the_real_arm_fails(tmp_path, monkeypatch):
    real = populate(tmp_path)
    real = {**real, 3: 1 - real[3]}
    patch(monkeypatch, real, 0.99)
    assert any("merge_concat differs from the real arm" in p for p in ve.check_cell(CELL, tmp_path, 200, 0.97))


def test_a_joint_arm_that_disagrees_with_the_rebuilt_merge_fails_the_gate(tmp_path, monkeypatch):
    real = populate(tmp_path)
    patch(monkeypatch, real, 0.90)
    problems = ve.check_cell(CELL, tmp_path, 200, 0.97)
    assert len([p for p in problems if "agrees with" in p]) == 4        # all four gate pairs


def test_smoke_threshold_is_nine_of_ten(tmp_path, monkeypatch):
    cid = "x1_smoke_qwen25_k4"
    outcomes = {q: 1 for q in range(10)}
    for arm in ve.CELLS[cid]["arms"]:
        path = tmp_path / cid
        path.mkdir(parents=True, exist_ok=True)
        (path / (arm + ".jsonl")).write_text("\n".join(json.dumps({"qid": q, "correct": v}) for q, v in outcomes.items()) + "\n")
    monkeypatch.setattr(ve.ae, "real_outcomes", lambda root, name, k: outcomes)
    for identical, ok in ((10, True), (9, True), (8, False)):
        monkeypatch.setattr(ve.ae, "token_agreement",
                            lambda root, name, k, a, b, i=identical: {"n": 10, "identical": i, "rate": i / 10})
        assert (ve.check_cell(cid, tmp_path, 10, 0.9, min_identical_smoke=9) == []) is ok


def test_every_x1_cell_has_its_gate_arms():
    for cid, cell in ve.CELLS.items():
        if cid.startswith("x1_") and "real" not in cid.split("_")[1:2]:
            if "smoke" in cid:
                continue
            assert {"merge_concat", "merge_right_aligned", "fanin_text_ids", "fanin_joint_concat", "fanin_joint_ra",
                    "fanin_joint_sink4", "merge_right_aligned_nosink4", "fanin_joint_ra_nosink4", "fanin_joint_ctx",
                    "fanin_joint_ra_ctx"} <= set(cell["arms"]), cid
