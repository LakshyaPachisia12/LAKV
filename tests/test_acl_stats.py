"""lakv/acl_stats.py: the paired statistics every ACL-main analysis uses. CPU only, no model."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lakv.acl_stats import (agreement, compare_paired, exact_mcnemar, holm, pair_up, paired_bootstrap_ci,  # noqa: E402
                            tost_equivalent, wilson)


def test_exact_mcnemar_known_values():
    assert exact_mcnemar(0, 0) == 1.0
    assert exact_mcnemar(5, 0) == pytest.approx(0.0625)
    assert exact_mcnemar(3, 3) == 1.0
    assert exact_mcnemar(10, 2) == pytest.approx(0.03857, abs=1e-4)
    assert exact_mcnemar(2, 10) == exact_mcnemar(10, 2)


def test_exact_mcnemar_agrees_with_lakv_stats():
    from lakv.stats import mcnemar_test
    a = [{"idx": i, "correct": c} for i, c in enumerate([1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1])]
    b = [{"idx": i, "correct": c} for i, c in enumerate([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0])]
    ref = mcnemar_test(a, b)
    assert exact_mcnemar(ref.n_a_only, ref.n_b_only) == pytest.approx(ref.p_value)


def test_wilson_edges():
    lo, hi = wilson(0, 10)
    assert lo == 0.0 or lo == pytest.approx(0.0, abs=1e-9)
    assert 0.25 < hi < 0.32
    lo, hi = wilson(10, 10)
    assert hi == pytest.approx(1.0, abs=1e-9) and 0.68 < lo < 0.75
    assert all(math.isnan(x) for x in wilson(0, 0))


def test_paired_bootstrap_is_seeded_and_brackets_the_observed_difference():
    a = [1] * 60 + [0] * 40
    b = [1] * 45 + [0] * 55
    lo, hi = paired_bootstrap_ci(a, b, 0.95, 4000, seed=3)
    assert (lo, hi) == paired_bootstrap_ci(a, b, 0.95, 4000, seed=3)
    assert lo < 0.15 < hi
    assert paired_bootstrap_ci(a, a) == (0.0, 0.0)
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1], [1, 0])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([], [])


def test_tost_is_the_90_ci_inside_the_margin():
    assert tost_equivalent((-0.03, 0.02), 0.05)
    assert not tost_equivalent((-0.03, 0.06), 0.05)
    assert not tost_equivalent((-0.05, 0.01), 0.05)       # touching the margin is not inside it


def test_agreement_normalises_answers_and_treats_none_as_its_own_answer():
    a = {0: "The Paris.", 1: "yes", 2: None, 3: "Rome"}
    b = {0: "paris", 1: "no", 2: None, 3: None, 4: "x"}
    out = agreement(a, b)
    assert out["n"] == 4 and out["agree"] == 2          # qid 4 is not in both; Paris~paris and None~None agree
    assert out["per_question"] == {0: True, 1: False, 2: True, 3: False}


def test_pair_up_and_compare_paired_skip_unscored_questions():
    a = {0: 1, 1: 1, 2: None, 3: 0, 4: 1}
    b = {0: 0, 1: 1, 2: 1, 3: 0, 5: 1}
    assert pair_up(a, b) == [0, 1, 3]
    cmp = compare_paired(a, b, n_boot=500)
    assert cmp.n == 3 and (cmp.a_only, cmp.b_only) == (1, 0)
    assert compare_paired({0: None}, {0: 1}) is None
    assert compare_paired(a, b, qids=[1, 3], n_boot=500).n == 2


def test_compare_paired_reports_equivalence_for_identical_arms():
    a = {q: q % 2 for q in range(100)}
    cmp = compare_paired(a, dict(a), n_boot=500)
    assert cmp.diff == 0 and cmp.p_mcnemar == 1.0 and cmp.equivalent(0.05)
    assert "EQUIVALENT" in cmp.line("A", "B", margin=0.05)


def test_holm_is_a_step_down_and_monotone():
    out = holm({"a": 0.01, "b": 0.02, "c": 0.03})
    assert out == pytest.approx({"a": 0.03, "b": 0.04, "c": 0.04})
    assert holm({"x": 0.9}) == {"x": 0.9}
    assert holm({"a": 0.5, "b": 0.001})["b"] == pytest.approx(0.002)
