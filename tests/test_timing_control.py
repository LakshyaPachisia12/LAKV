"""scripts/timing_control.py on the tiny CPU model: the arms are the matrix's arms, interleaved, and summarised right."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))

import timing_control as tc  # noqa: E402
from test_condition_runner import context, params, rows  # noqa: E402,F401  (pytest fixture)
from harness import condition_runner as runner  # noqa: E402
from harness.condition_plan import make_plan  # noqa: E402

SETTINGS = {"prompt_template": "v2_neutral_b", "max_new_tokens": 8, "few_shot": 0}
BASE = {"model": "org/tiny", "dataset": "hotpotqa"}


def make_runners(context, arms=tc.ARMS):
    return {arm: tc.ArmRunner(arm, tc.arm_params(arm, BASE, SETTINGS, SETTINGS), context, 0) for arm in arms}


def test_arm_params_match_the_matrix_conditions():
    assert make_plan(tc.arm_params("real", BASE, SETTINGS, SETTINGS)).config_name == make_plan(params()).config_name
    b1 = make_plan(tc.arm_params("b1_text", BASE, SETTINGS, SETTINGS))
    assert b1.config_name == make_plan(params(relay="text", content_matched=True)).config_name
    msg = make_plan(tc.arm_params("message_text", BASE, SETTINGS, SETTINGS))
    assert msg.config_name == make_plan(params(relay="text")).config_name
    with pytest.raises(ValueError):
        tc.arm_params("wrong", BASE, SETTINGS, SETTINGS)


def test_rotation_gives_every_arm_every_position():
    arms = list(tc.ARMS)
    orders = [tc.rotated(arms, p) for p in range(3)]
    assert all(sorted(o) == sorted(arms) for o in orders)
    for i in range(3):
        assert sorted(o[i] for o in orders) == sorted(arms)


def test_timed_rows_reproduce_the_matrix_rows_and_are_interleaved(context):
    runners = make_runners(context)
    clock = iter(range(10_000)).__next__
    timed = tc.time_arms(runners, [0, 1, 2], warmup_ids=[3], device="cpu", clock=lambda: float(clock()))
    assert len(timed) == 9
    assert [r["arm"] for r in timed[:3]] == ["real", "b1_text", "message_text"]
    assert [r["arm"] for r in timed[3:6]] == ["b1_text", "message_text", "real"]
    assert all(r["wall_s"] == 1.0 for r in timed)                     # one clock tick per timed question
    # the same answers as the matrix's own run of these conditions
    runner.run_plan(make_plan(params()), params(), [0, 1, 2], 0, context)
    logged = {row["qid"]: row for row in rows(context)}
    for r in timed:
        if r["arm"] == "real":
            assert r["predicted"] == logged[r["qid"]]["predicted"] and r["score"] == logged[r["qid"]]["score"]


def test_cache_receivers_prefill_fewer_tokens_than_b1_text_receivers(context):
    timed = tc.time_arms(make_runners(context, ("real", "b1_text")), [0, 1], warmup_ids=[], device="cpu")
    by = {(r["arm"], r["qid"]): r for r in timed}
    for q in (0, 1):
        assert by[("real", q)]["receiver_prefill_tokens"] < by[("b1_text", q)]["receiver_prefill_tokens"]


def test_summarize_pairs_and_skips():
    rows_ = []
    for q, (a, b, c) in enumerate([(1.0, 2.0, 1.5), (2.0, 3.0, 1.0), (1.0, 2.0, 2.0)]):
        for arm, wall in (("real", a), ("b1_text", b), ("message_text", c)):
            rows_.append({"qid": q, "arm": arm, "score": 1, "skip_reason": None, "wall_s": wall,
                          "hop_latencies_s": [0.1, wall], "receiver_prefill_tokens": 10 if arm == "real" else 100,
                          "peak_mem_mb": None, "predicted": "x"})
    rows_.append({"qid": 3, "arm": "real", "score": 0, "skip_reason": "out of memory", "wall_s": 9.0,
                  "hop_latencies_s": None, "receiver_prefill_tokens": 0, "peak_mem_mb": None, "predicted": None})
    s = tc.summarize(rows_, n_boot=200)
    assert s["n_questions"] == 3
    pair = s["pairs"]["real_minus_b1_text"]
    assert pair["wall_diff_s"]["mean"] == pytest.approx(-1.0) and pair["first_faster"] == 3
    assert pair["identical_answers"] == 3
    assert s["arms"]["real"]["receiver_prefill_tokens_mean"] == 10
    assert s["arms"]["b1_text"]["wall_median_s"] == 2.0
