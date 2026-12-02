"""Every script that imports harness/ or lakv/ must start from the repo root with PYTHONPATH unset.

Each is run as `python <script> --help` in a subprocess, from the repo root. Only scripts that use argparse are run, so
--help exits before the script does any work (a script without argparse would run for real)."""
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IMPORTS_REPO = re.compile(r"^\s*(from|import)\s+(harness|lakv|lakv_v2)\b", re.M)


def scripts_to_check():
    found = []
    for folder in ("scripts", "search"):
        for name in sorted(os.listdir(os.path.join(ROOT, folder))):
            if not name.endswith(".py"):
                continue
            with open(os.path.join(ROOT, folder, name), encoding="utf-8") as f:
                text = f.read()
            if "argparse" in text and IMPORTS_REPO.search(text):
                found.append(f"{folder}/{name}")
    return found


def test_the_check_covers_the_scripts_that_broke_or_could_break():
    found = scripts_to_check()
    for name in ("search/plot_results.py", "scripts/make_tables.py", "scripts/export_prompts.py",
                 "scripts/attention_mass.py"):
        assert name in found


@pytest.mark.parametrize("script", scripts_to_check())
def test_help_works_from_the_repo_root_without_pythonpath(script):
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run([sys.executable, script, "--help"], cwd=ROOT, env=env, capture_output=True, text=True,
                            timeout=300)
    assert result.returncode == 0, result.stderr[-600:]
    assert "usage" in result.stdout.lower()
