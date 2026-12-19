"""scripts/analyze_exp1.py on synthetic outcomes: the decomposition telescopes exactly and the reading rules classify."""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_exp1 as ae  # noqa: E402
from lakv.acl_stats import compare_paired  # noqa: E402


def arms_with_rates(rates, n=400, seed=0):
    """Nested outcomes: arm i is correct on the first rate_i * n shuffled questions (so differences are real, paired)."""
    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    return {arm: {q: int(order.index(q) < round(rate * n)) for q in range(n)} for arm, rate in rates.items()}


RATES = {"fanin_text_ids": 0.60, "fanin_joint_sink4": 0.56, "fanin_joint_concat": 0.50, "fanin_joint_ra": 0.46,
         "merge_right_aligned": 0.45}


def test_steps_sum_to_the_total_gap_exactly():
    dec = ae.decompose(arms_with_rates(RATES))
    assert abs(dec["sum_of_steps"] - dec["total"].diff) < 1e-12
    assert abs(dec["total"].diff - 0.15) < 1e-9
    assert [round(c.diff, 4) for c in dec["steps"].values()] == [0.04, 0.06, 0.04, 0.01]


def test_steps_telescope_even_with_unscored_questions_in_one_arm():
    arms = arms_with_rates(RATES)
    for q in range(0, 400, 7):
        arms["fanin_joint_ra"][q] = None
    dec = ae.decompose(arms)
    assert dec["n"] == 400 - len(range(0, 400, 7))
    assert abs(dec["sum_of_steps"] - dec["total"].diff) < 1e-12


def arms_for_reading(context_share):
    total = 0.20
    sink4 = 0.60 - context_share * total
    return arms_with_rates({"fanin_text_ids": 0.60, "fanin_joint_sink4": sink4, "fanin_joint_concat": sink4 - 0.01,
                            "fanin_joint_ra": 0.40 + 0.01, "merge_right_aligned": 0.40, "nosink4": 0.40})


def test_classification_rules():
    arms = arms_for_reading(0.8)                           # 80% of the gap is the context step
    dec = ae.decompose(arms)
    flat = compare_paired(arms["merge_right_aligned"], arms["merge_right_aligned"])     # nosink4 changes nothing
    assert ae.classify(dec, flat) == "context-bound"
    helped = compare_paired(arms_with_rates({"a": 0.52, "b": 0.40})["a"], arms_with_rates({"a": 0.52, "b": 0.40})["b"])
    assert ae.classify(dec, helped) == "mixed"             # both a large context step and a sink fix: neither alone
    little_ctx = ae.decompose(arms_for_reading(0.2))
    assert ae.classify(little_ctx, helped) == "sink-bound"
    assert ae.classify(little_ctx, flat) == "mixed"


def test_no_gap_means_not_reproduced():
    arms = arms_with_rates({"fanin_text_ids": 0.50, "fanin_joint_sink4": 0.5, "fanin_joint_concat": 0.5,
                            "fanin_joint_ra": 0.5, "merge_right_aligned": 0.49})
    assert ae.classify(ae.decompose(arms), None) == "gap not reproduced"
