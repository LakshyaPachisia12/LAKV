"""CPU tests for harness/power.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.power import (  # noqa: E402
    cell_probs,
    clopper_pearson,
    critical_k,
    exact_power,
    min_n_for_power,
    normal_approx_n,
    simulate_power,
)
from harness.stats import exact_mcnemar_p  # noqa: E402


def test_cell_probs():
    assert cell_probs(0.12, 0.10) == pytest.approx((0.11, 0.01))
    with pytest.raises(ValueError):
        cell_probs(0.08, 0.10)


def test_critical_k_matches_harness_stats():
    for n_disc in (5, 6, 10, 20, 37):
        k = critical_k(n_disc, 0.05)
        if k >= 0:
            assert exact_mcnemar_p(k, n_disc - k) <= 0.05
        assert exact_mcnemar_p(k + 1, n_disc - k - 1) > 0.05


def test_critical_k_small_counts_never_reject():
    # with 5 discordant pairs the smallest possible p is 2/32 = 0.0625 > 0.05
    assert critical_k(5, 0.05) == -1
    assert critical_k(0, 0.05) == -1
    assert critical_k(6, 0.05) == 0


def test_no_gap_power_is_at_most_alpha():
    assert exact_power(200, 0.2, 0.0) <= 0.05


def test_exact_and_simulated_power_agree():
    exact = exact_power(300, 0.2, 0.08)
    simulated = simulate_power(300, 0.2, 0.08, n_sims=4000, seed=1)
    assert simulated == pytest.approx(exact, abs=0.03)


def test_min_n_reaches_target_and_is_near_normal_approximation():
    n = min_n_for_power(0.2, 0.10, target=0.8, step=10)
    assert exact_power(n, 0.2, 0.10) >= 0.8
    assert exact_power(n - 10, 0.2, 0.10) < 0.8
    assert n == pytest.approx(normal_approx_n(0.2, 0.10), rel=0.15)


def test_clopper_pearson_known_value():
    low, high = clopper_pearson(6, 50)
    assert low == pytest.approx(0.0453, abs=0.001)
    assert high == pytest.approx(0.2431, abs=0.001)
    assert clopper_pearson(0, 10)[0] == 0.0


def test_critical_table_matches_critical_k():
    from harness.power import critical_table
    table = critical_table(40, 0.05)
    assert len(table) == 41
    for n_disc in (0, 5, 6, 17, 40):
        assert table[n_disc] == critical_k(n_disc, 0.05)


def test_exact_power_matches_direct_sum():
    from scipy import stats as scipy_stats
    n, d, gap = 60, 0.25, 0.1
    share = ((d + gap) / 2) / d
    direct = 0.0
    for n_disc in range(n + 1):
        k = critical_k(n_disc, 0.05)
        if k < 0:
            continue
        reject = scipy_stats.binom.cdf(k, n_disc, share) + scipy_stats.binom.sf(n_disc - k - 1, n_disc, share)
        direct += scipy_stats.binom.pmf(n_disc, n, d) * reject
    assert exact_power(n, d, gap) == pytest.approx(direct, rel=1e-9)
