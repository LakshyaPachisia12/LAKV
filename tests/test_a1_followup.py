"""CPU tests for harness/a1_followup.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.a1_followup import (  # noqa: E402
    differing_questions,
    divergence_rows,
    has_per_position_data,
    largest_hop_diffs,
)


def _row(idx, same_parsed=True, same_raw=True, diffs=(0.5, 1.0)):
    comps = []
    for hop, diff in enumerate(diffs, start=1):
        comps.append({"hop": hop, "logits": {"max_abs_diff": diff, "n_positions": 10, "top1_agree": 1.0,
                                             "top1_agree_decisive": 1.0, "mean_kl": 0.001}})
    return {"idx": idx, "same_parsed_answer": same_parsed, "same_raw_answer": same_raw,
            "hop_comparisons": comps, "intermediate_first_divergence": [None, 12],
            "cache_arm": {"answer": "a", "correct": 1}, "text_arm": {"answer": "b", "correct": 0}}


def test_differing_questions():
    rows = [_row(0), _row(1, same_parsed=False, same_raw=False), _row(2, same_raw=False)]
    assert differing_questions(rows, "same_parsed_answer") == [1]
    assert differing_questions(rows, "same_raw_answer") == [1, 2]


def test_has_per_position_data():
    assert not has_per_position_data([_row(0)])
    row = _row(1)
    row["hop_comparisons"][0]["logits"]["step_margins"] = [0.1]
    assert has_per_position_data([row])


def test_largest_hop_diffs_sorted():
    rows = [_row(0, diffs=(0.5, 3.0)), _row(1, same_parsed=False, diffs=(2.0, 0.1))]
    top = largest_hop_diffs(rows, k=2)
    assert [(t["idx"], t["hop"]) for t in top] == [(0, 2), (1, 1)]
    assert top[1]["answer_differs"] is True


def test_largest_hop_diffs_skips_missing_logits():
    row = _row(0)
    row["hop_comparisons"].append({"hop": 3, "length_ok": False})
    assert len(largest_hop_diffs([row], k=10)) == 2


def test_divergence_rows():
    rows = [_row(0), _row(4)]
    out = divergence_rows(rows, [4])
    assert len(out) == 1
    assert out[0]["idx"] == 4
    assert out[0]["intermediate_first_divergence"] == [None, 12]
