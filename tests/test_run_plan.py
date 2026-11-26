"""CPU tests for harness/run_plan.py and scripts/make_gpu_run_plan.py."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.run_plan import (  # noqa: E402
    arm_seconds_per_question,
    changed_files,
    command_line,
    directory_size_mb,
    eot_total_seconds,
    file_sha256,
    format_duration,
    free_disk_gb,
    mean_of,
    rerun_total_seconds,
    scaled_seconds,
)


def test_mean_and_scaling():
    assert mean_of([1.0, 2.0, 6.0]) == 3.0
    assert scaled_seconds(10.0, 8.0, 10.0) == 8.0


def test_arm_seconds_per_question():
    per_question = arm_seconds_per_question(10.0, {"real": 9.0, "none": 7.2, "wrong": 6.3})
    assert per_question == {"real": 10.0, "none": pytest.approx(8.0), "wrong": pytest.approx(7.0)}


def test_rerun_and_eot_totals():
    totals = rerun_total_seconds({"real": 10.0, "none": 8.0, "wrong": 7.0}, n_questions=300, pool_size=100)
    assert totals == {"arms": 7500.0, "donor_prepass": 1000.0, "total": 8500.0}
    assert eot_total_seconds(10.0, 100) == 2000.0


def test_format_duration():
    assert format_duration(600) == "10 min"
    assert format_duration(9000) == "2.50 h"


def test_command_line_rejects_spaces():
    assert command_line(["python", "a.py", "--n", "3"]) == "python a.py --n 3"
    with pytest.raises(ValueError):
        command_line(["python", "a b"])


def test_file_helpers(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"abc")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_bytes(b"x" * 1000)
    assert file_sha256(tmp_path / "a.txt").startswith("ba7816bf")
    assert directory_size_mb(tmp_path) == pytest.approx(0.001003)
    assert free_disk_gb(tmp_path) > 0


def test_changed_files_in_a_throwaway_repo(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "a.py").write_text("x = 1\n")
    (tmp_path / "docs.md").write_text("a\n")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True).stdout.strip()
    (tmp_path / "docs.md").write_text("b\n")
    git("commit", "-qam", "docs only")
    assert changed_files(tmp_path, base, ["code"]) == []
    (tmp_path / "code" / "a.py").write_text("x = 2\n")
    git("commit", "-qam", "code")
    assert changed_files(tmp_path, base, ["code"]) == ["code/a.py"]


def load_script():
    spec = importlib.util.spec_from_file_location("make_gpu_run_plan", ROOT / "scripts" / "make_gpu_run_plan.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_commands_write_every_argument_and_match_the_scripts_parsers():
    plan = load_script()
    rerun = plan.rerun_command("C:/pool").split()
    eot = plan.eot_command().split()
    rerun_args = importlib.util.spec_from_file_location("rp", ROOT / "scripts" / "rep_penalty_rerun.py")
    module = importlib.util.module_from_spec(rerun_args)
    rerun_args.loader.exec_module(module)
    parsed = module.parse_args(rerun[2:])
    assert (parsed.n, parsed.repetition_penalty, parsed.arms) == (300, 1.0, ["real", "none", "wrong"])
    assert parsed.donor_pool_dir == "C:/pool" and parsed.length_matched_pool_size == 100
    eot_spec = importlib.util.spec_from_file_location("eo", ROOT / "scripts" / "eot_token_test.py")
    eot_module = importlib.util.module_from_spec(eot_spec)
    eot_spec.loader.exec_module(eot_module)
    assert eot_module.parse_args(eot[2:]).n == 100
    assert "--resume_dir results/rep_penalty/run_X" in plan.resume_command("C:/pool", "results/rep_penalty/run_X")


def test_render_plan_has_the_required_sections(tmp_path):
    plan = load_script()
    facts = {"a1_seconds": 10.0, "saved": {"real": 9.0, "none": 7.2, "wrong": 6.3}, "n_a1": 50,
             "code_changes": [], "base_commit": "c0802cb", "environment_same": True, "free_gb": 26.0,
             "pool_gb": 18.9, "results_mb": 26.0, "pool_dir": "C:/pool"}
    text = plan.render_plan(facts)
    for heading in ("## 1. Commands", "## 2. Is the code identical", "## 3. Time, disk, output, resume",
                    "## 4. Before starting"):
        assert heading in text
    assert "Answer: **yes**" in text
    facts["code_changes"] = ["lakv/pipeline.py"]
    assert "Answer: **no**" in plan.render_plan(facts)
