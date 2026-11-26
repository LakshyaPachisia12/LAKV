"""CPU tests for harness/run_compare.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.run_compare import by_idx, compare_runs, extract_block, same_blocks  # noqa: E402


def _row(idx, q="q", hops=("a", "b"), raw="ans", correct=True):
    return {"idx": idx, "question": q, "hop_texts": list(hops), "raw_answer": raw, "correct": correct}


def test_by_idx_filters():
    rows = by_idx([_row(0), _row(5), _row(120)], max_idx=100)
    assert sorted(rows) == [0, 5]


def test_identical_runs():
    old = by_idx([_row(0), _row(1, correct=False)], 100)
    new = by_idx([_row(0), _row(1, correct=False)], 100)
    result = compare_runs(old, new)
    assert result["same_raw_answer"] == 2
    assert result["same_all_hop_texts"] == 2
    assert result["label_differs"] == 0
    assert result["old_correct"] == 1
    assert result["new_correct"] == 1


def test_differences_are_counted():
    old = by_idx([_row(0, raw="x", correct=True), _row(1, hops=("a", "c"))], 100)
    new = by_idx([_row(0, raw="y", correct=False), _row(1)], 100)
    result = compare_runs(old, new)
    assert result["same_raw_answer"] == 1
    assert result["differing_raw_idx"] == [0]
    assert result["same_all_hop_texts"] == 1
    assert result["label_differs"] == 1


def test_extract_block():
    src = "aaa START body END tail"
    assert extract_block(src, "START", "END") == "START body "
    assert extract_block(src, "MISSING", "END") == ""
    assert extract_block("x START rest", "START", "END") == "START rest"


def test_same_blocks():
    a = "p = 1\nq = 2\n"
    b = "p = 1\nq = 3\n"
    result = same_blocks(a, b, {"p": ("p =", "\n"), "q": ("q =", "\n"), "r": ("r =", "\n")})
    assert result[0] == {"block": "p", "found": True, "identical": True}
    assert result[1] == {"block": "q", "found": True, "identical": False}
    assert result[2] == {"block": "r", "found": False, "identical": False}
