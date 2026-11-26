"""Gate A3: harness/stats.py on fake data with known answers."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.stats import (  # noqa: E402
    bootstrap_diff_ci,
    compare_arms,
    exact_mcnemar_p,
    holm_adjust,
    paired_counts,
)


# ── exact McNemar: values worked out by hand ────────────────────────────────

def test_no_discordant_pairs_gives_one():
    assert exact_mcnemar_p(0, 0) == 1.0


def test_reviewer_case_zero_vs_two_is_half():
    # 2 * P(X <= 0 | n=2) = 2 * 1/4 = 0.5. The paper called this pair significant.
    assert exact_mcnemar_p(0, 2) == 0.5
    assert exact_mcnemar_p(2, 0) == 0.5


def test_one_vs_nine():
    # 2 * (C(10,0) + C(10,1)) / 2^10 = 2 * 11 / 1024
    assert exact_mcnemar_p(1, 9) == pytest.approx(22 / 1024)


def test_balanced_counts_cap_at_one():
    assert exact_mcnemar_p(5, 5) == 1.0
    assert exact_mcnemar_p(1, 1) == 1.0


def test_symmetry():
    assert exact_mcnemar_p(3, 17) == exact_mcnemar_p(17, 3)


def test_large_counts_match_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    for a_only, b_only in [(111, 12), (9, 19), (34, 5), (38, 36), (0, 32)]:
        expected = scipy_stats.binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue
        assert exact_mcnemar_p(a_only, b_only) == pytest.approx(expected, rel=1e-9)


# ── paired counts ───────────────────────────────────────────────────────────

def test_paired_counts_uses_shared_questions_only():
    a = {0: 1, 1: 1, 2: 0, 3: 0, 4: 1}
    b = {0: 1, 1: 0, 2: 1, 3: 0, 9: 1}
    counts = paired_counts(a, b)
    assert counts == {"n": 4, "both": 1, "a_only": 1, "b_only": 1, "neither": 1}


# ── bootstrap CI ────────────────────────────────────────────────────────────

def test_identical_arms_give_zero_interval():
    a = {i: i % 2 for i in range(50)}
    ci = bootstrap_diff_ci(a, dict(a), n_boot=500)
    assert ci["diff"] == 0.0
    assert ci["low"] == 0.0
    assert ci["high"] == 0.0


def test_always_better_gives_hundred():
    a = {i: 1 for i in range(30)}
    b = {i: 0 for i in range(30)}
    ci = bootstrap_diff_ci(a, b, n_boot=500)
    assert ci["low"] == 100.0
    assert ci["high"] == 100.0


def test_ci_width_matches_normal_approximation():
    # 200 questions: A-only 30, B-only 10, so the difference is +10 points.
    a, b = {}, {}
    for i in range(200):
        if i < 30:
            a[i], b[i] = 1, 0
        elif i < 40:
            a[i], b[i] = 0, 1
        elif i < 120:
            a[i], b[i] = 1, 1
        else:
            a[i], b[i] = 0, 0
    ci = bootstrap_diff_ci(a, b, n_boot=4000, seed=1)
    assert ci["diff"] == pytest.approx(10.0)
    assert ci["low"] < 10.0 < ci["high"]
    # paired SE of the difference: sqrt((b + c)/n - d^2) / sqrt(n), d = 0.10
    se = math.sqrt((40 / 200) - 0.10 ** 2) / math.sqrt(200) * 100
    expected_half_width = 1.96 * se
    half_width = (ci["high"] - ci["low"]) / 2
    assert half_width == pytest.approx(expected_half_width, rel=0.15)


def test_bootstrap_is_reproducible_with_seed():
    a = {i: (i * 7) % 3 == 0 for i in range(60)}
    b = {i: (i * 5) % 4 == 0 for i in range(60)}
    a = {k: int(v) for k, v in a.items()}
    b = {k: int(v) for k, v in b.items()}
    assert bootstrap_diff_ci(a, b, n_boot=300, seed=3) == bootstrap_diff_ci(a, b, n_boot=300, seed=3)


# ── Holm ────────────────────────────────────────────────────────────────────

def test_holm_known_example():
    # sorted: 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 = 0.04 -> running max 0.06
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])


def test_holm_caps_at_one():
    assert holm_adjust([0.5, 0.9]) == [1.0, 1.0]


# ── timeouts two ways ───────────────────────────────────────────────────────

def test_timeouts_as_wrong_and_excluded():
    a = {0: 1, 1: 1, 2: 1, 3: 0}
    b = {0: 1, 1: 0, 2: 1, 3: 0}
    result = compare_arms(a, b, timeouts_a={2}, timeouts_b=set(), n_boot=200)
    as_wrong = result["as_wrong"]
    assert as_wrong["n"] == 4
    assert (as_wrong["a_only"], as_wrong["b_only"]) == (1, 1)   # question 2 now favours B
    excluded = result["excluded"]
    assert excluded["n"] == 3
    assert (excluded["a_only"], excluded["b_only"]) == (1, 0)
    assert result["timeouts_a"] == 1
