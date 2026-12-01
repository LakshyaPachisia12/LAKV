"""Cluster bootstrap in harness/stats.py (QuALITY: 300 questions on 17 articles)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.stats import (  # noqa: E402
    bootstrap_accuracy_ci,
    cluster_bootstrap_accuracy_ci,
    cluster_bootstrap_diff_ci,
)


def correlated_arm(n_articles=17, per_article=18, right_articles=8):
    """Every question of an article is right or wrong together: the strongest clustering."""
    outcomes = {}
    clusters = {}
    for article in range(n_articles):
        for j in range(per_article):
            question = article * per_article + j
            outcomes[question] = 1 if article < right_articles else 0
            clusters[question] = f"article{article}"
    return outcomes, clusters


def test_point_value_is_plain_accuracy():
    outcomes = {0: 1, 1: 0, 2: 1, 3: 1}
    result = bootstrap_accuracy_ci(outcomes, n_boot=200)
    assert result["value"] == 75.0
    assert result["n_clusters"] == 4


def test_cluster_value_is_pooled_accuracy_not_mean_of_clusters():
    # cluster a: 1 of 1 right; cluster b: 0 of 3 right. Pooled = 1/4, mean of cluster means = 50.
    outcomes = {0: 1, 1: 0, 2: 0, 3: 0}
    clusters = {0: "a", 1: "b", 2: "b", 3: "b"}
    result = cluster_bootstrap_accuracy_ci(outcomes, clusters, n_boot=200)
    assert result["value"] == 25.0
    assert result["n_clusters"] == 2


def test_cluster_ci_is_wider_than_plain_ci_when_articles_are_correlated():
    outcomes, clusters = correlated_arm()
    plain = bootstrap_accuracy_ci(outcomes, n_boot=2000)
    clustered = cluster_bootstrap_accuracy_ci(outcomes, clusters, n_boot=2000)
    plain_width = plain["high"] - plain["low"]
    cluster_width = clustered["high"] - clustered["low"]
    assert cluster_width > 3 * plain_width
    assert clustered["n_clusters"] == 17
    assert clustered["n_questions"] == 306


def test_all_right_has_zero_width():
    outcomes = {i: 1 for i in range(10)}
    clusters = {i: i // 5 for i in range(10)}
    result = cluster_bootstrap_accuracy_ci(outcomes, clusters, n_boot=100)
    assert (result["low"], result["high"]) == (100.0, 100.0)


def test_questions_without_a_cluster_are_left_out():
    outcomes = {0: 1, 1: 0, 2: 1}
    clusters = {0: "a", 1: "a"}
    result = cluster_bootstrap_accuracy_ci(outcomes, clusters, n_boot=100)
    assert result["n_questions"] == 2
    assert result["value"] == 50.0


def test_no_clusters_raises():
    with pytest.raises(ValueError):
        cluster_bootstrap_accuracy_ci({0: 1}, {}, n_boot=10)


def test_same_seed_gives_same_interval():
    outcomes, clusters = correlated_arm()
    first = cluster_bootstrap_accuracy_ci(outcomes, clusters, n_boot=300, seed=3)
    second = cluster_bootstrap_accuracy_ci(outcomes, clusters, n_boot=300, seed=3)
    assert first == second


def test_diff_ci_identical_arms_is_zero():
    outcomes, clusters = correlated_arm()
    result = cluster_bootstrap_diff_ci(outcomes, dict(outcomes), clusters, n_boot=200)
    assert (result["diff"], result["low"], result["high"]) == (0.0, 0.0, 0.0)


def test_diff_ci_uses_shared_questions_and_signs():
    a = {0: 1, 1: 1, 2: 1, 3: 1, 9: 0}
    b = {0: 0, 1: 0, 2: 0, 3: 0, 8: 1}
    clusters = {0: "x", 1: "x", 2: "y", 3: "y", 8: "z", 9: "z"}
    result = cluster_bootstrap_diff_ci(a, b, clusters, n_boot=200)
    assert result["diff"] == 100.0
    assert result["n_questions"] == 4
    assert result["low"] == 100.0
