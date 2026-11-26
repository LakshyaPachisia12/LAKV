"""Power of the paired exact McNemar test (tested in tests/test_power.py).

Model: each question independently falls in one of four cells. With discordant rate d and
true accuracy gap g (arm A minus arm B, as fractions):
  P(A right, B wrong) = (d + g) / 2,  P(A wrong, B right) = (d - g) / 2,
the rest concordant. Requires 0 <= g <= d. The test rejects when the exact two-sided
McNemar p-value from the discordant counts (b, c) is <= alpha.
"""

import math
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import stats as scipy_stats

from harness.stats import exact_mcnemar_p


def cell_probs(d: float, gap: float) -> Tuple[float, float]:
    """(P(A only right), P(B only right)); raises if the gap is larger than the discordant rate."""
    if gap < 0 or gap > d:
        raise ValueError(f"gap {gap} must be between 0 and the discordant rate {d}")
    return (d + gap) / 2, (d - gap) / 2


def critical_k(n_discordant: int, alpha: float) -> int:
    """Largest k with exact McNemar p(k, D - k) <= alpha, or -1 if none (reject iff min(b, c) <= k)."""
    if n_discordant == 0:
        return -1
    ks = np.arange(0, n_discordant // 2 + 1)
    p_values = np.minimum(1.0, 2.0 * scipy_stats.binom.cdf(ks, n_discordant, 0.5))
    allowed = ks[p_values <= alpha]
    if allowed.size == 0:
        return -1
    return int(allowed.max())


_CRITICAL_CACHE: Dict[float, list] = {}


def critical_table(n_max: int, alpha: float) -> np.ndarray:
    """critical_k for every D in 0..n_max (cached per alpha, extended as needed)."""
    table = _CRITICAL_CACHE.setdefault(alpha, [])
    while len(table) <= n_max:
        table.append(critical_k(len(table), alpha))
    return np.array(table[: n_max + 1])


def exact_power(n: int, d: float, gap: float, alpha: float = 0.05) -> float:
    """Power summed exactly over the number of discordant pairs D ~ Binomial(n, d).

    Given D, b ~ Binomial(D, P(A only) / d); the test rejects when b <= k(D) or
    b >= D - k(D). With k(D) = -1 both terms are 0, so D values that can never reject
    drop out without a special case.
    """
    p_a, _p_b = cell_probs(d, gap)
    share_a = p_a / d
    n_disc = np.arange(0, n + 1)
    weights = scipy_stats.binom.pmf(n_disc, n, d)
    k = critical_table(n, alpha)
    low_tail = scipy_stats.binom.cdf(k, n_disc, share_a)
    high_tail = scipy_stats.binom.sf(n_disc - k - 1, n_disc, share_a)
    return float(np.sum(weights * (low_tail + high_tail)))


def simulate_power(n: int, d: float, gap: float, n_sims: int = 5000, seed: int = 0,
                   alpha: float = 0.05) -> float:
    """Monte Carlo power: draw paired outcomes, run harness.stats.exact_mcnemar_p on (b, c)."""
    p_a, p_b = cell_probs(d, gap)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, [p_a, p_b, 1.0 - p_a - p_b], size=n_sims)
    cache: Dict[Tuple[int, int], float] = {}
    n_reject = 0
    for b, c, _rest in draws:
        key = (int(b), int(c))
        if key not in cache:
            cache[key] = exact_mcnemar_p(key[0], key[1])
        if cache[key] <= alpha:
            n_reject += 1
    return n_reject / n_sims


def min_n_for_power(d: float, gap: float, target: float = 0.8, alpha: float = 0.05,
                    step: int = 10, n_max: int = 20000) -> Optional[int]:
    """Smallest n on a grid of `step` with exact power >= target (None if not reached by n_max).

    Exact McNemar power is not perfectly monotone in n (discreteness), so this is the
    first grid point that reaches the target.
    """
    n = step
    while n <= n_max:
        if exact_power(n, d, gap, alpha) >= target:
            return n
        n += step
    return None


def clopper_pearson(successes: int, trials: int, level: float = 0.95) -> Tuple[float, float]:
    """Exact binomial confidence interval for a proportion."""
    tail = (1 - level) / 2
    low = 0.0 if successes == 0 else scipy_stats.beta.ppf(tail, successes, trials - successes + 1)
    high = 1.0 if successes == trials else scipy_stats.beta.ppf(1 - tail, successes + 1, trials - successes)
    return float(low), float(high)


def normal_approx_n(d: float, gap: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Textbook (Connor 1987) McNemar sample size, as a sanity check on the exact search."""
    z_a = scipy_stats.norm.ppf(1 - alpha / 2)
    z_b = scipy_stats.norm.ppf(power)
    numerator = (z_a * math.sqrt(d) + z_b * math.sqrt(d - gap ** 2)) ** 2
    return int(math.ceil(numerator / gap ** 2))
