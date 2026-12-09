"""Paired statistics for the ACL-main experiments (docs/reassessment/RESULTS_LOG.md R-033 onwards). No torch, no model.

One place for the tests the pre-registrations name, so every analysis script uses the same code:
  exact_mcnemar          two-sided exact binomial McNemar on paired binary outcomes (same test as lakv/stats.py)
  paired_bootstrap_ci    percentile CI of the paired difference in accuracy (question resampling, seeded)
  tost_equivalent        two one-sided tests at alpha: equivalent iff the (1-2*alpha) CI lies inside (-margin, +margin)
  wilson                 Wilson score interval for a proportion
  agreement              exact-agreement rate of two prediction lists (normalised answers), with Wilson CI
  compare_paired         everything above for two {qid: bool} outcome maps, paired on the shared qids

Outcomes are {qid: 0/1/bool}; a qid with None (skipped) on either side never pairs.
"""
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest

from lakv.qa_scoring import normalize_answer


def exact_mcnemar(a_only: int, b_only: int) -> float:
    """Two-sided exact binomial McNemar p from the two discordant counts (1.0 when there are none)."""
    n = a_only + b_only
    return 1.0 if n == 0 else float(binomtest(a_only, n, 0.5).pvalue)


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (c - h, c + h)


def paired_bootstrap_ci(a: Sequence[int], b: Sequence[int], level: float = 0.95, n_boot: int = 10000,
                        seed: int = 0) -> Tuple[float, float]:
    """Percentile CI of mean(a) - mean(b) over paired questions (in proportion points, not percent)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("paired_bootstrap_ci needs two equal-length, non-empty outcome lists")
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def tost_equivalent(diff_ci90: Tuple[float, float], margin: float) -> bool:
    """TOST at alpha=0.05 via the 90% CI: equivalent iff the whole interval lies strictly inside (-margin, +margin)."""
    return -margin < diff_ci90[0] and diff_ci90[1] < margin


def pair_up(a: Dict[int, Optional[int]], b: Dict[int, Optional[int]]) -> List[int]:
    return sorted(q for q in set(a) & set(b) if a[q] is not None and b[q] is not None)


def agreement(preds_a: Dict[int, Optional[str]], preds_b: Dict[int, Optional[str]]) -> dict:
    """Exact agreement of two prediction maps after answer normalisation; a None prediction agrees only with None."""
    qids = sorted(set(preds_a) & set(preds_b))

    def norm(x):
        return None if x is None else normalize_answer(x)
    same = [norm(preds_a[q]) == norm(preds_b[q]) for q in qids]
    k, n = sum(same), len(same)
    lo, hi = wilson(k, n)
    return {"n": n, "agree": k, "rate": (k / n) if n else float("nan"), "ci95": (lo, hi),
            "per_question": dict(zip(qids, same))}


@dataclass
class PairedComparison:
    n: int
    acc_a: float
    acc_b: float
    a_only: int
    b_only: int
    p_mcnemar: float
    diff: float                       # acc_a - acc_b, proportion points
    ci95: Tuple[float, float]
    ci90: Tuple[float, float]

    def equivalent(self, margin: float) -> bool:
        return tost_equivalent(self.ci90, margin)

    def line(self, name_a: str = "A", name_b: str = "B", margin: Optional[float] = None) -> str:
        s = (f"{name_a} {100*self.acc_a:5.1f}% vs {name_b} {100*self.acc_b:5.1f}%  n={self.n}  "
             f"diff {100*self.diff:+5.1f}pp 95%CI [{100*self.ci95[0]:+5.1f},{100*self.ci95[1]:+5.1f}]  "
             f"{self.a_only}/{self.b_only} discordant  exact McNemar p={self.p_mcnemar:.4f}")
        if margin is not None:
            s += (f"  TOST +-{100*margin:.0f}pp: 90%CI [{100*self.ci90[0]:+5.1f},{100*self.ci90[1]:+5.1f}] -> "
                  f"{'EQUIVALENT' if self.equivalent(margin) else 'not shown equivalent'}")
        return s


def compare_paired(a: Dict[int, Optional[int]], b: Dict[int, Optional[int]], n_boot: int = 10000,
                   seed: int = 0, qids: Optional[Iterable[int]] = None) -> Optional[PairedComparison]:
    """Paired comparison on the shared, scored qids (optionally restricted to `qids`). None if nothing pairs."""
    shared = pair_up(a, b)
    if qids is not None:
        keep = set(qids)
        shared = [q for q in shared if q in keep]
    if not shared:
        return None
    av = [int(bool(a[q])) for q in shared]
    bv = [int(bool(b[q])) for q in shared]
    a_only = sum(1 for x, y in zip(av, bv) if x and not y)
    b_only = sum(1 for x, y in zip(av, bv) if y and not x)
    return PairedComparison(
        n=len(shared), acc_a=sum(av) / len(av), acc_b=sum(bv) / len(bv), a_only=a_only, b_only=b_only,
        p_mcnemar=exact_mcnemar(a_only, b_only), diff=(sum(av) - sum(bv)) / len(av),
        ci95=paired_bootstrap_ci(av, bv, 0.95, n_boot, seed), ci90=paired_bootstrap_ci(av, bv, 0.90, n_boot, seed))


def holm(pvalues: Dict[str, float]) -> Dict[str, float]:
    """Holm-adjusted p-values (step-down), for a named family."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[name] = running
    return out
