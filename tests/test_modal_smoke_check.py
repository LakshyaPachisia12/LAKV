"""The Modal smoke gate: wrong-donor arms may leave a few questions unscored; every other arm may not."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import modal_runner  # noqa: E402


def _write(root, cell, arm, correct):
    d = Path(root) / "results" / "matrix_smoke" / cell
    d.mkdir(parents=True, exist_ok=True)
    (d / (arm.replace("@", "_") + ".jsonl")).write_text(
        "\n".join(json.dumps({"qid": i, "correct": c}) for i, c in enumerate(correct)), encoding="utf-8")


def _setup(tmp_path, monkeypatch, wrong):
    monkeypatch.setattr(modal_runner, "REMOTE_ROOT", str(tmp_path))
    ok = [1, 0] * 5
    for arm in ("real", "real@text"):
        _write(tmp_path, "c", arm, ok)
    for arm in ("wrong", "wrong@text"):
        _write(tmp_path, "c", arm, wrong)
    return ["real", "real@text", "wrong", "wrong@text"]


def test_two_unscored_wrong_rows_pass(tmp_path, monkeypatch):
    arms = _setup(tmp_path, monkeypatch, [1, None, None, 1, 0, 0, 0, 0, 1, 0])
    assert modal_runner.check_smoke("c", arms) == []


def test_too_many_unscored_wrong_rows_fail(tmp_path, monkeypatch):
    arms = _setup(tmp_path, monkeypatch, [None, None, None, None, 0, 0, 0, 0, 1, 0])
    assert len(modal_runner.check_smoke("c", arms)) == 2


def test_unscored_row_in_a_real_arm_still_fails(tmp_path, monkeypatch):
    arms = _setup(tmp_path, monkeypatch, [1] * 10)
    _write(tmp_path, "c", "real", [1, None] + [0] * 8)
    assert len(modal_runner.check_smoke("c", arms)) == 1


def test_missing_wrong_rows_fail(tmp_path, monkeypatch):
    arms = _setup(tmp_path, monkeypatch, [1] * 7)
    assert len(modal_runner.check_smoke("c", arms)) == 2


def test_band_wrong_cell_may_leave_unscored_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(modal_runner, "REMOTE_ROOT", str(tmp_path))
    _write(tmp_path, "bp", "real", [1, None, 0, 1, None, 0, 0, 0, 1, 0])
    assert modal_runner.check_smoke("bp", ["real"], {"band": "middle", "band_op": "wrong"}) == []
    assert len(modal_runner.check_smoke("bp", ["real"], {"band": "middle", "band_op": "zero10"})) == 1
    assert len(modal_runner.check_smoke("bp", ["real"])) == 1


def test_verify_command_only_for_novelty_wave_cells():
    assert modal_runner.verify_command("bp_ref_llama31_n100", True)[1:] == ["scripts/verify_exp3to6.py", "bp_ref_llama31_n100", "--smoke"]
    assert modal_runner.verify_command("rc_llama31_caps_n200", False)[1:] == ["scripts/verify_exp3to6.py", "rc_llama31_caps_n200"]
    assert modal_runner.verify_command("b1_gsm8k_llama31_n300", True) is None
