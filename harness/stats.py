"""Paired statistics for the audit (CLAUDE.md rule 4), tested in tests/test_harness_stats.py.

Outcomes are dicts {question_idx: 0 or 1}. Two arms are compared only on the
questions both have. Every comparison reports its discordant counts.

  paired_counts       2x2 table of two arms' outcomes on shared questions
  exact_mcnemar_p     exact two-sided McNemar p-value from the discordant counts
  bootstrap_diff_ci   paired bootstrap 95% CI of the accuracy difference (points)
  holm_adjust         Holm step-down adjusted p-values
  bootstrap_accuracy_ci          plain bootstrap 95% CI of one arm's accuracy (points)
  cluster_bootstrap_accuracy_ci  same, but resamples clusters (e.g. QuALITY articles)
  cluster_bootstrap_diff_ci      paired difference of two arms, resampling clusters
  compare_arms        all of the above for one pair, timeouts handled two ways
"""

import math
import random
from typing import Dict, List, Optional, Sequence, Set


def paired_counts(outcomes_a: Dict[int, int], outcomes_b: Dict[int, int]) -> Dict[str, int]:
    """Counts on the questions both arms have.

    a_only = A right and B wrong; b_only = B right and A wrong.
    """
    shared = sorted(set(outcomes_a) & set(outcomes_b))
    counts = {"n": len(shared), "both": 0, "a_only": 0, "b_only": 0, "neither": 0}
    for idx in shared:
        a = outcomes_a[idx]
        b = outcomes_b[idx]
        if a == 1 and b == 1:
            counts["both"] += 1
        elif a == 1 and b == 0:
            counts["a_only"] += 1
        elif a == 0 and b == 1:
            counts["b_only"] += 1
        else:
            counts["neither"] += 1
    return counts


def exact_mcnemar_p(a_only: int, b_only: int) -> float:
    """Exact two-sided McNemar p-value.

    Under the null, each discordant question is equally likely to favour
    either arm, so min(a_only, b_only) follows Binomial(a_only + b_only, 0.5).
    Two-sided p = 2 * P(X <= min), capped at 1. With no discordant pairs, p = 1.
    """
    n_discordant = a_only + b_only
    if n_discordant == 0:
        return 1.0
    smaller = min(a_only, b_only)
    tail = 0
    for k in range(smaller + 1):
        tail += math.comb(n_discordant, k)
    p_value = 2.0 * tail / (2 ** n_discordant)
    return min(1.0, p_value)


def accuracy_points(outcomes: Dict[int, int], questions: Sequence[int]) -> float:
    if len(questions) == 0:
        return float("nan")
    return 100.0 * sum(outcomes[i] for i in questions) / len(questions)


def bootstrap_diff_ci(outcomes_a: Dict[int, int], outcomes_b: Dict[int, int],
                      n_boot: int = 10000, seed: int = 0, alpha: float = 0.05) -> Dict[str, float]:
    """Paired bootstrap CI of accuracy(A) - accuracy(B), in percentage points.

    Each resample draws questions with replacement and uses both arms' outcome
    on the same drawn question.
    """
    shared = sorted(set(outcomes_a) & set(outcomes_b))
    n = len(shared)
    if n == 0:
        raise ValueError("no shared questions")
    per_question_diff = [outcomes_a[i] - outcomes_b[i] for i in shared]
    observed = 100.0 * sum(per_question_diff) / n

    rng = random.Random(seed)
    resampled = []
    for _ in range(n_boot):
        total = 0
        for _ in range(n):
            total += per_question_diff[rng.randrange(n)]
        resampled.append(100.0 * total / n)
    resampled.sort()

    low_index = int(math.floor((alpha / 2) * n_boot))
    high_index = int(math.ceil((1 - alpha / 2) * n_boot)) - 1
    return {"diff": observed, "low": resampled[low_index], "high": resampled[high_index],
            "n_boot": n_boot, "seed": seed}


def _percentile_interval(resampled: List[float], alpha: float) -> Dict[str, float]:
    resampled = sorted(resampled)
    n_boot = len(resampled)
    low_index = int(math.floor((alpha / 2) * n_boot))
    high_index = int(math.ceil((1 - alpha / 2) * n_boot)) - 1
    return {"low": resampled[low_index], "high": resampled[high_index]}


def bootstrap_accuracy_ci(outcomes: Dict[int, int], n_boot: int = 10000, seed: int = 0,
                          alpha: float = 0.05) -> Dict[str, float]:
    """Bootstrap CI of one arm's accuracy, in percentage points. Each question is its own cluster."""
    clusters = {question: question for question in outcomes}
    return cluster_bootstrap_accuracy_ci(outcomes, clusters, n_boot=n_boot, seed=seed, alpha=alpha)


def _cluster_sums(values: Dict[int, float], clusters: Dict[int, object]) -> List[List[float]]:
    """[sum of values, number of questions] for each cluster. Only questions that have a cluster count."""
    by_cluster: Dict[object, List[float]] = {}
    for question in sorted(values):
        if question not in clusters:
            continue
        totals = by_cluster.setdefault(clusters[question], [0.0, 0])
        totals[0] += values[question]
        totals[1] += 1
    return [by_cluster[key] for key in sorted(by_cluster, key=str)]


def _cluster_bootstrap(sums: List[List[float]], n_boot: int, seed: int, alpha: float) -> Dict[str, float]:
    """Resample whole clusters with replacement. The statistic is total / count, as a percentage."""
    if not sums:
        raise ValueError("no questions with a cluster")
    total = sum(item[0] for item in sums)
    count = sum(item[1] for item in sums)
    rng = random.Random(seed)
    n_clusters = len(sums)
    resampled = []
    for _ in range(n_boot):
        drawn_total = 0.0
        drawn_count = 0
        for _ in range(n_clusters):
            item = sums[rng.randrange(n_clusters)]
            drawn_total += item[0]
            drawn_count += item[1]
        resampled.append(100.0 * drawn_total / drawn_count)
    interval = _percentile_interval(resampled, alpha)
    return {"value": 100.0 * total / count, "low": interval["low"], "high": interval["high"],
            "n_clusters": n_clusters, "n_questions": count, "n_boot": n_boot, "seed": seed}


def cluster_bootstrap_accuracy_ci(outcomes: Dict[int, int], clusters: Dict[int, object], n_boot: int = 10000,
                                  seed: int = 0, alpha: float = 0.05) -> Dict[str, float]:
    """Bootstrap CI of one arm's accuracy (points) that resamples clusters instead of questions.

    clusters maps question index to its cluster (for QuALITY, the article id). Questions of one article are not
    independent, so the plain CI is too narrow when a test split has few articles.
    """
    return _cluster_bootstrap(_cluster_sums(outcomes, clusters), n_boot, seed, alpha)


def cluster_bootstrap_diff_ci(outcomes_a: Dict[int, int], outcomes_b: Dict[int, int], clusters: Dict[int, object],
                              n_boot: int = 10000, seed: int = 0, alpha: float = 0.05) -> Dict[str, float]:
    """Paired CI of accuracy(A) - accuracy(B) in points, resampling clusters. Shared questions only."""
    shared = sorted(set(outcomes_a) & set(outcomes_b))
    differences = {question: outcomes_a[question] - outcomes_b[question] for question in shared}
    result = _cluster_bootstrap(_cluster_sums(differences, clusters), n_boot, seed, alpha)
    result["diff"] = result.pop("value")
    return result


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values, returned in the input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        value = min(1.0, (m - rank) * p_values[i])
        running_max = max(running_max, value)
        adjusted[i] = running_max
    return adjusted


def _compare(outcomes_a, outcomes_b, n_boot, seed) -> Dict[str, object]:
    counts = paired_counts(outcomes_a, outcomes_b)
    shared = sorted(set(outcomes_a) & set(outcomes_b))
    result = {
        "n": counts["n"],
        "acc_a": accuracy_points(outcomes_a, shared),
        "acc_b": accuracy_points(outcomes_b, shared),
        "a_only": counts["a_only"],
        "b_only": counts["b_only"],
        "p_exact_mcnemar": exact_mcnemar_p(counts["a_only"], counts["b_only"]),
    }
    if counts["n"] > 0:
        result["ci"] = bootstrap_diff_ci(outcomes_a, outcomes_b, n_boot=n_boot, seed=seed)
    return result


def compare_arms(outcomes_a: Dict[int, int], outcomes_b: Dict[int, int],
                 timeouts_a: Optional[Set[int]] = None, timeouts_b: Optional[Set[int]] = None,
                 n_boot: int = 10000, seed: int = 0) -> Dict[str, object]:
    """Compare two arms, with timeouts handled two ways.

    timeouts_a / timeouts_b: question indices where that arm hit its budget.
      as_wrong  a timed-out question is scored 0 for that arm;
      excluded  questions where either arm timed out are dropped.
    """
    timeouts_a = timeouts_a or set()
    timeouts_b = timeouts_b or set()

    as_wrong_a = {i: (0 if i in timeouts_a else v) for i, v in outcomes_a.items()}
    as_wrong_b = {i: (0 if i in timeouts_b else v) for i, v in outcomes_b.items()}

    drop = timeouts_a | timeouts_b
    excluded_a = {i: v for i, v in outcomes_a.items() if i not in drop}
    excluded_b = {i: v for i, v in outcomes_b.items() if i not in drop}

    return {
        "timeouts_a": len(timeouts_a),
        "timeouts_b": len(timeouts_b),
        "as_wrong": _compare(as_wrong_a, as_wrong_b, n_boot, seed),
        "excluded": _compare(excluded_a, excluded_b, n_boot, seed),
    }
