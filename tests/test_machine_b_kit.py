"""scripts/machine_b_checks.py (every function) and the consistency of scripts/setup_machine_b.ps1 with the matrix.

The PowerShell file is never run here. It is read as text, and parsed (not executed) when Windows PowerShell exists."""
import json
import os
import re
import shutil
import subprocess
import sys

import pytest
import yaml

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import machine_b_checks as mb  # noqa: E402

PS1 = os.path.join(ROOT, "scripts", "setup_machine_b.ps1")


def real_matrix():
    with open(os.path.join(ROOT, "configs", "matrix.yaml")) as f:
        return yaml.safe_load(f)


def summary(passed=True, agreement=1.0, failures=()):
    return {"verdict": {"passed": passed, "failures": list(failures),
                        "answer_agreement": {"parsed_agreement": agreement}}}


# ── helper functions ────────────────────────────────────────────────────────────────────────────────────────────

def test_newest_summary_picks_the_latest_run(tmp_path):
    older = tmp_path / "a1v2_20261201_100000"
    newer = tmp_path / "a1v2_20261201_110000"
    for folder, mtime in ((older, 1000), (newer, 2000)):
        folder.mkdir()
        file = folder / "summary.json"
        file.write_text("{}")
        os.utime(file, (mtime, mtime))
    assert mb.newest_summary(str(tmp_path)) == str(newer / "summary.json")


def test_newest_summary_with_nothing(tmp_path):
    assert mb.newest_summary(str(tmp_path)) is None
    assert mb.newest_summary(str(tmp_path / "missing")) is None


def test_verdict_message_pass_with_full_agreement():
    passed, text = mb.verdict_message(summary(True, 1.0))
    assert passed and "PASSED" in text and "1.00" in text and "pre-registered" not in text


def test_verdict_message_pass_with_low_agreement_still_passes_but_says_what_to_record():
    passed, text = mb.verdict_message(summary(True, 0.92))
    assert passed
    assert "0.92" in text and "below the pre-registered 0.95" in text and "ARM_PARITY" in text


def test_verdict_message_fail_lists_the_failures():
    passed, text = mb.verdict_message(summary(False, 1.0, ["2 position/mask continuity problems"]))
    assert not passed and "FAILED" in text and "continuity" in text


def test_verdict_message_with_no_agreement_number():
    passed, text = mb.verdict_message(summary(True, None))
    assert passed and "n/a" in text


def test_arm_file_name_matches_run_matrix():
    assert mb.arm_file_name("real@text") == "real_text.jsonl"
    assert mb.arm_file_name("wrong") == "wrong.jsonl"


def test_count_rows_ignores_blank_lines(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n')
    assert mb.count_rows(str(path)) == 2
    assert mb.count_rows(str(tmp_path / "none.jsonl")) is None


def test_smoke_report_ok_and_problems(tmp_path):
    matrix = {"cells": [{"id": "c", "arms": ["real", "real@text", "none"]}]}
    folder = tmp_path / "c"
    folder.mkdir()
    for name in ("real.jsonl", "real_text.jsonl"):
        (folder / name).write_text("{}\n" * 5)
    ok, text = mb.smoke_report(matrix, "c", str(tmp_path), 5)
    assert not ok and "none: None rows" in text
    (folder / "none.jsonl").write_text("{}\n" * 4)
    ok, text = mb.smoke_report(matrix, "c", str(tmp_path), 5)
    assert not ok and "none: 4 rows (want 5)" in text
    (folder / "none.jsonl").write_text("{}\n" * 5)
    assert mb.smoke_report(matrix, "c", str(tmp_path), 5) == (True, "3 arms, 5 questions each")
    assert mb.smoke_report(matrix, "missing", str(tmp_path), 5)[0] is False


def test_folder_size_gb(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"x" * 1000)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(b"y" * 500)
    assert mb.folder_size_gb(str(tmp_path)) == pytest.approx(1500 / 1e9)


def test_download_ignores_the_duplicate_mistral_weights():
    assert "consolidated*" in mb.IGNORED_FILES
    assert not any(pattern.startswith("model") or "safetensors" in pattern for pattern in mb.IGNORED_FILES)


def test_parser_knows_every_subcommand():
    parser = mb.build_parser()
    assert parser.parse_args(["cuda"]).command == "cuda"
    assert parser.parse_args(["hf_login"]).command == "hf_login"
    assert parser.parse_args(["download", "--model", "m"]).model == "m"
    assert parser.parse_args(["a1_verdict", "--dir", "d"]).dir == "d"
    assert parser.parse_args(["smoke_rows", "--cell", "c"]).n == 5
    assert set(mb.COMMANDS) == {"cuda", "hf_login", "download", "a1_verdict", "smoke_rows"}


def test_command_a1_verdict_and_exit_codes(tmp_path, capsys):
    folder = tmp_path / "a1v2_x"
    folder.mkdir()
    (folder / "summary.json").write_text(json.dumps(summary(True, 1.0)))
    with pytest.raises(SystemExit) as passed:
        mb.main(["a1_verdict", "--dir", str(tmp_path)])
    assert passed.value.code == 0
    assert "PASSED" in capsys.readouterr().out
    (folder / "summary.json").write_text(json.dumps(summary(False, 0.5, ["x"])))
    with pytest.raises(SystemExit) as failed:
        mb.main(["a1_verdict", "--dir", str(tmp_path)])
    assert failed.value.code == 1
    with pytest.raises(SystemExit) as missing:
        mb.main(["a1_verdict", "--dir", str(tmp_path / "nothing")])
    assert missing.value.code == 1


# ── the PowerShell file ─────────────────────────────────────────────────────────────────────────────────────────

def ps1_text():
    with open(PS1, encoding="utf-8") as f:
        return f.read()


def test_the_script_names_exactly_the_machine_b_models():
    matrix = real_matrix()
    machine_b = {m["name"] for m in matrix["models"].values() if m["machine"] == "B"}
    named = set(re.findall(r'Name = "([^"]+)"', ps1_text()))
    assert named == machine_b


def test_each_smoke_cell_exists_and_uses_its_model():
    matrix = real_matrix()
    cells = {cell["id"]: cell for cell in matrix["cells"]}
    for name, cell_id in re.findall(r'Name = "([^"]+)".*?SmokeCell = "([^"]+)"', ps1_text()):
        assert cell_id in cells
        assert matrix["models"][cells[cell_id]["model"]]["name"] == name
        assert matrix["models"][cells[cell_id]["model"]]["machine"] == "B"


def test_the_script_calls_only_subcommands_that_exist():
    used = set(re.findall(r'Invoke-Check @\("([a-z_0-9]+)"', ps1_text()))
    used |= set(re.findall(r'Invoke-Check @\("([a-z_0-9]+)", "--', ps1_text()))
    assert used and used <= set(mb.COMMANDS)


def test_the_script_uses_the_matrix_branch_bf16_and_exit_codes():
    text = ps1_text()
    assert 'Branch = "exp/matrix-runner"' in text
    assert '"--dtype", "bfloat16"' in text
    assert "exit 1" in text and "exit 0" in text
    assert "PASS" in text and "FAIL" in text and "SKIP" in text
    assert "-DryRun" in text or "$DryRun" in text


def test_the_script_has_no_pipeline_chain_operators_that_windows_powershell_5_lacks():
    code = "\n".join(line for line in ps1_text().splitlines() if not line.lstrip().startswith("#"))
    assert " && " not in code and " || " not in code


@pytest.mark.skipif(shutil.which("powershell") is None, reason="Windows PowerShell not found")
def test_the_script_parses():
    command = ("$e=$null;$t=$null;[void][System.Management.Automation.Language.Parser]::ParseFile("
               f"'{PS1}',[ref]$t,[ref]$e);$e.Count")
    result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                            capture_output=True, text=True, timeout=60)
    assert result.stdout.strip() == "0", result.stdout + result.stderr
