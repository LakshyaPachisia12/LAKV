"""scripts/modal_fp32_check.py without launching anything: the command it builds, the paths it uses, and that the module imports."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import modal_fp32_check as w  # noqa: E402
import exp1_fp32_check as chk  # noqa: E402


def test_full_command_reads_the_bundle_and_writes_only_the_output_folder():
    (command,) = w.build_commands("all", "4", smoke=False)
    assert command[:4] == ["python", "scripts/exp1_fp32_check.py", "run", "--model"] and "all" in command
    assert command[command.index("--src_root") + 1] == w.SRC_DIR
    assert command[command.index("--sets_json") + 1] == f"{w.SRC_DIR}/sets.json"
    assert command[command.index("--out") + 1] == w.OUT_DIR and "--limit" not in command
    assert w.OUT_DIR != w.SRC_DIR and w.SMOKE_OUT_DIR not in (w.OUT_DIR, w.SRC_DIR)


def test_smoke_is_qwen25_only_limited_and_in_its_own_folder():
    (command,) = w.build_commands("all", "4", smoke=True)
    assert command[command.index("--model") + 1] == "qwen25"
    assert command[command.index("--limit") + 1] == str(w.SMOKE_LIMIT)
    assert command[command.index("--out") + 1] == w.SMOKE_OUT_DIR


def test_bad_arguments_are_refused():
    with pytest.raises(SystemExit):
        w.build_commands("llama", "4", smoke=False)
    with pytest.raises(SystemExit):
        w.build_commands("all", "four", smoke=False)


def test_the_built_command_parses_with_the_scripts_own_parser(tmp_path):
    """Every flag the wrapper passes exists in exp1_fp32_check.py (a typo would only show up on the GPU otherwise)."""
    import argparse
    import re
    source = (ROOT / "scripts" / "exp1_fp32_check.py").read_text(encoding="utf-8")
    flags = set(re.findall(r'add_argument\("(--[a-z_0-9]+)"', source))
    for smoke in (False, True):
        (command,) = w.build_commands("all", "4", smoke=smoke)
        used = {c for c in command if c.startswith("--")}
        assert used <= flags, used - flags


def test_dry_run_from_a_real_shaped_bundle_reaches_both_models(tmp_path):
    """The staged bundle layout (sets.json + logs/run_condition) is what the remote run reads; the dry run needs no model."""
    import json
    stage = tmp_path / "stage"
    stage.mkdir()
    pairs = {f"{a} vs {b}": [3, 5] for a, b in chk.PAIRS}
    (stage / "sets.json").write_text(json.dumps({
        "qwen25_k4": {"model": chk.MODELS["qwen25"], "k": 4, "pairs": pairs},
        "qwen3_8b_k4": {"model": chk.MODELS["qwen3_8b"], "k": 4, "pairs": pairs}}), encoding="utf-8")
    code = chk.main(["run", "--model", "all", "--k", "4", "--src_root", str(stage), "--sets_json", str(stage / "sets.json"),
                     "--out", str(tmp_path / "out"), "--dry_run"])
    assert code == 0 and not (tmp_path / "out").exists()      # nothing was written, no model loaded
