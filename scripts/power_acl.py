"""Monte-Carlo power for the ACL-main pre-registrations (R-037..R-040). CPU only, seeded.

Paired binary outcomes: per question, (A only, B only, both/neither) with probabilities (pa, pb, rest). Power is the share of
simulated experiments in which the pre-registered decision rule fires. Discordance rates come from the finished K=2 data.

  python scripts/power_acl.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
RNG = np.random.default_rng(20261209)
SIMS = 4000


def draw(n, pa, pb):
    x = RNG.multinomial(n, [pa, pb, 1 - pa - pb], size=SIMS)
    return x[:, 0], x[:, 1]


def p_mcnemar(a, b):
    n = a + b
    return 1.0 if n == 0 else binomtest(int(a), int(n), 0.5).pvalue


def power_mcnemar(n, pa, pb, alpha=0.05):
    a, b = draw(n, pa, pb)
    return float(np.mean([p_mcnemar(x, y) < alpha for x, y in zip(a, b)]))


def power_tost(n, pa, pb, margin, alpha=0.05):
    """Equivalent iff the (1-2alpha) normal CI of the paired difference lies inside (-margin, margin)."""
    a, b = draw(n, pa, pb)
    d = (a - b) / n
    se = np.sqrt(np.maximum(a + b - (a - b) ** 2 / n, 1e-12)) / n
    z = 1.6449
    return float(np.mean((d - z * se > -margin) & (d + z * se < margin)))


def power_noninferior(n, pa, pb, margin, alpha=0.05):
    """A not worse than B by more than `margin`: one-sided lower bound of (A - B) above -margin."""
    a, b = draw(n, pa, pb)
    d = (a - b) / n
    se = np.sqrt(np.maximum(a + b - (a - b) ** 2 / n, 1e-12)) / n
    return float(np.mean(d - 1.6449 * se > -margin))


if __name__ == "__main__":
    print("A  order swap, right_aligned, n=300 per model, TOST +-5pp on the paired accuracy difference")
    for disc in (0.01, 0.03, 0.10, 0.20):
        print(f"   discordant share {disc:4.2f} (split evenly): power {power_tost(300, disc/2, disc/2, 0.05):.3f}")
    print("A  order swap, concat, n=300: McNemar, forward vs reversed; K=2 data had child-0-only 10% vs child-1-only 60% (Qwen2.5)")
    for pa, pb in ((0.14, 0.03), (0.10, 0.04), (0.07, 0.05)):
        print(f"   A-only {pa:.2f} / B-only {pb:.2f}: power {power_mcnemar(300, pa, pb):.3f}")
    print("A  K scaling, n=100: right_aligned vs concat (K=2 observed 51/11 discordant of 300 = .17/.037)")
    for pa, pb in ((0.17, 0.037), (0.12, 0.03), (0.08, 0.03)):
        print(f"   A-only {pa:.3f} / B-only {pb:.3f}: McNemar power {power_mcnemar(100, pa, pb):.3f}")
    print("A  K scaling, n=100: right_aligned vs real@text, non-inferiority margin 8pp (K=2 observed 20/20 of 300 = .067/.067)")
    for disc in (0.10, 0.133, 0.20):
        print(f"   true diff 0, discordant {disc:.3f}: power {power_noninferior(100, disc/2, disc/2, 0.08):.3f}")
    print("C  context ablation, n=100: McNemar of an arm vs real (real_prefix vs real was 20/3 discordant = .20/.03)")
    for pa, pb in ((0.20, 0.03), (0.12, 0.03), (0.08, 0.03), (0.05, 0.03)):
        print(f"   A-only {pa:.2f} / B-only {pb:.2f} (diff {100*(pa-pb):+.0f}pp): power {power_mcnemar(100, pa, pb):.3f}")
    print("T  trunc15 vs fill15+mask, Qwen3-8B 2Wiki n=100: equivalence within +-10pp / McNemar")
    for disc in (0.10, 0.20, 0.30):
        print(f"   discordant {disc:.2f} even split: TOST +-10pp power {power_tost(100, disc/2, disc/2, 0.10):.3f}")
    for pa, pb in ((0.15, 0.05), (0.10, 0.05)):
        print(f"   A-only {pa:.2f} / B-only {pb:.2f}: McNemar power {power_mcnemar(100, pa, pb):.3f}")
