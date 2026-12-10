"""scripts/analyze_batch3.py on synthetic finished cells (no model, no real data)."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("analyze_batch3", Path(__file__).resolve().parent.parent / "scripts" / "analyze_batch3.py")
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)


def write(root, cell, arm, flags):
    d = Path(root) / "results" / "matrix" / cell
    d.mkdir(parents=True, exist_ok=True)
    with open(d / (arm.replace("@", "_") + ".jsonl"), "w") as f:
        for q, c in enumerate(flags):
            f.write(json.dumps({"qid": q, "correct": c}) + "\n")


class Args:
    seed = 0

    def __init__(self, root):
        self.new_root = str(root)


def test_fanin2wiki_primary_and_holm(tmp_path, capsys):
    for key in ("qwen25", "qwen3_8b"):
        cell = f"p2_fanin_merge_{key}_2wiki_n300"
        write(tmp_path, cell, "real", [1] * 30 + [0] * 70)
        write(tmp_path, cell, "merge_right_aligned", [1] * 60 + [0] * 40)
        write(tmp_path, cell, "real@text", [1] * 58 + [0] * 42)
        write(tmp_path, cell, "none", [1] * 10 + [0] * 90)
    ab.analyse_fanin(Args(tmp_path))
    out = capsys.readouterr().out
    assert "[PRIMARY] merge_right_aligned vs real" in out and "Holm-adjusted" in out and "EQUIVALENT" in out


def test_fanin2wiki_reports_incomplete_cells(tmp_path, capsys):
    write(tmp_path, "p2_fanin_merge_qwen25_2wiki_n300", "real", [1, 0, 1])
    ab.analyse_fanin(Args(tmp_path))
    assert "not complete yet" in capsys.readouterr().out


def test_deleg2wiki_primary_line(tmp_path, capsys):
    cell = "deleg2_c_qwen25_2wiki"
    base = [1] * 40 + [0] * 60
    for arm, flags in (("none", [1] * 20 + [0] * 80), ("real", base), ("real_sinks_only", base), ("real_prefix", [1] * 55 + [0] * 45),
                       ("real_top10_ctx", [1] * 60 + [0] * 40), ("real@text", base)):
        write(tmp_path, cell, arm, flags)
    ab.analyse_deleg(Args(tmp_path))
    out = capsys.readouterr().out
    assert "[PRIMARY] real_top10_ctx vs real" in out and "only confirmatory test" in out
