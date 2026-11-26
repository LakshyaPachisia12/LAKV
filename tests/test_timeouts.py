"""CPU tests for harness/timeouts.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.timeouts import (  # noqa: E402
    accuracy_two_ways,
    cap_summary,
    finished_indicator,
    is_skipped,
    outcomes_and_timeouts,
    scored_records,
    token_lengths,
)


def word_count(text):
    return len(text.split())


def _rec(idx, em=False, timeout=False, turns=(), children=(), skipped=False):
    record = {"idx": idx, "em": em, "hit_max_turns": timeout,
              "turn_texts": list(turns), "child_texts": list(children), "audit_logs": []}
    if skipped:
        record["audit_logs"] = [{"skipped": True}]
    return record


def test_is_skipped_reads_flag_and_audit_logs():
    assert is_skipped({"skipped": True})
    assert is_skipped({"audit_logs": [{"skipped": True}]})
    assert not is_skipped({"audit_logs": [{"skipped": False}]})
    assert not is_skipped({})


def test_scored_records_drops_skipped_and_high_idx():
    records = [_rec(0), _rec(1, skipped=True), _rec(2), _rec(60)]
    assert [r["idx"] for r in scored_records(records, max_idx=50)] == [0, 2]


def test_outcomes_and_timeouts():
    records = [_rec(0, em=True), _rec(1, timeout=True), _rec(2)]
    outcomes, timeouts = outcomes_and_timeouts(records)
    assert outcomes == {0: 1, 1: 0, 2: 0}
    assert timeouts == {1}


def test_token_lengths_handles_none():
    assert token_lengths(["a b", None, ""], word_count) == [2, 0, 0]


def test_cap_summary_counts_hits_and_longest():
    records = [_rec(0, turns=["w " * 299, "short"], children=["w " * 198]),
               _rec(1, turns=["w " * 10], children=["w " * 50])]
    summary = cap_summary(records, word_count, root_cap=300, child_cap=200, slack=2)
    assert summary["longest_root_turn_tokens"] == 299
    assert summary["longest_child_call_tokens"] == 198
    assert summary["root_turns_at_cap"] == 1
    assert summary["child_calls_at_cap"] == 1


def test_accuracy_two_ways():
    outcomes = {0: 1, 1: 0, 2: 1, 3: 0}
    timeouts = {1, 3}
    result = accuracy_two_ways(outcomes, timeouts)
    assert result["acc_timeouts_as_wrong"] == pytest.approx(50.0)
    assert result["acc_timeouts_excluded"] == pytest.approx(100.0)
    assert result["n_finished"] == 2


def test_accuracy_two_ways_all_timed_out():
    result = accuracy_two_ways({0: 0, 1: 0}, {0, 1})
    assert result["acc_timeouts_as_wrong"] == 0.0
    assert result["acc_timeouts_excluded"] is None


def test_finished_indicator():
    assert finished_indicator({0: 1, 1: 0, 2: 0}, {1}) == {0: 1, 1: 0, 2: 1}


def test_timeout_indicator():
    from harness.timeouts import timeout_indicator
    assert timeout_indicator({0: 1, 1: 0, 2: 0}, {1, 2}) == {0: 0, 1: 1, 2: 1}


def test_timeout_pair_tests_counts_and_holm():
    from harness.timeouts import timeout_pair_tests
    indicators = {
        "real": {0: 0, 1: 0, 2: 0, 3: 1},
        "zeroed": {0: 1, 1: 1, 2: 0, 3: 1},
        "lm": {0: 1, 3: 0},
    }
    results = timeout_pair_tests(indicators, [("zeroed", "real"), ("lm", "real")])
    assert (results[0]["n"], results[0]["b"], results[0]["c"]) == (4, 2, 0)
    assert results[0]["p"] == 0.5
    assert results[0]["timeout_rate_first"] == 75.0
    assert (results[1]["n"], results[1]["b"], results[1]["c"]) == (2, 1, 1)
    assert results[1]["p"] == 1.0
    assert results[0]["p_holm"] == 1.0   # 0.5 * 2, capped
    assert results[1]["p_holm"] == 1.0
