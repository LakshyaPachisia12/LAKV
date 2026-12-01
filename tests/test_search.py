"""Checks for the search kit. Run: python -m pytest tests/test_search.py -q"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "search"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from hp_common import check_tunable, get_question_ids  # noqa: E402
from plot_results import exact_mcnemar  # noqa: E402
from run_matrix import split_arm  # noqa: E402


def test_dev_and_test_never_overlap():
    for dataset in ["hotpotqa", "2wiki", "longctx", "gsm8k"]:
        dev = set(get_question_ids(dataset, "dev"))
        test = set(get_question_ids(dataset, "test"))
        assert len(dev) == 100
        assert len(test) == 300
        assert dev.isdisjoint(test)


def test_dev_split_is_fixed():
    assert get_question_ids("hotpotqa", "dev") == get_question_ids("hotpotqa", "dev")


def test_control_arms_cannot_be_tuned():
    for arm in ["none", "wrong", "zeroed", "random"]:
        with pytest.raises(ValueError):
            check_tunable({"arm": arm})
    check_tunable({"arm": "real"})


def test_split_arm():
    assert split_arm("wrong@text") == ("wrong", "text")
    assert split_arm("real") == ("real", "cache")


def test_mcnemar_reviewer_case():
    # Reviewer fQAF case: 2 discordant, same direction -> p = 0.5
    assert abs(exact_mcnemar(0, 2) - 0.5) < 1e-12
    assert exact_mcnemar(0, 0) == 1.0


# ── cluster CI in the matrix summary (QuALITY) ──────────────────────────────

def test_arm_table_has_cluster_columns_only_when_clusters_are_given(capsys):
    from plot_results import print_arm_table
    arms = {"real": {0: 1, 1: 1, 2: 0, 3: 0}, "none": {0: 0, 1: 0, 2: 0, 3: 1}}
    print_arm_table(arms)
    plain = capsys.readouterr().out
    assert "cluster CI" not in plain

    print_arm_table(arms, {0: "a", 1: "a", 2: "b", 3: "b"})
    clustered = capsys.readouterr().out
    assert "cluster CI" in clustered
    assert "real-arm" in clustered


def test_cluster_columns_for_the_real_arm_has_no_difference():
    from plot_results import cluster_columns
    real = {0: 1, 1: 0, 2: 1, 3: 0}
    clusters = {0: "a", 1: "a", 2: "b", 3: "b"}
    assert "real-arm" not in cluster_columns("real", real, real, clusters)
    assert "real-arm" in cluster_columns("none", {0: 0, 1: 0, 2: 0, 3: 0}, real, clusters)


def test_cell_dataset_reads_params():
    from plot_results import cell_dataset
    assert cell_dataset({"real": [{"params": {"dataset": "longctx"}}]}) == "longctx"
    assert cell_dataset({"real": []}) is None
