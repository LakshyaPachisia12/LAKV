"""The "full text" arm of Experiment 3 (R-096 follow-up): the content-matched text relay (the receiver re-reads the sender's WHOLE
stream as text, passages included) with a capped or swapped-task sender. CPU, tiny random-weight model."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import RoundTripTokenizer, fake_question  # noqa: E402
from harness.condition_plan import make_plan  # noqa: E402
from harness.condition_runner import apply_plan_overrides  # noqa: E402
from test_b1_pipeline import DTYPES, REAL, TEXT, build, tiny_model  # noqa: E402

BASE = {"model": "m/x", "dataset": "hotpotqa", "layout": "chain", "relay": "text", "arm": "real",
        "prompt_template": "v2_neutral_c", "max_new_tokens": 64, "few_shot": 0, "content_matched": True}


def run(arm, **agent0):
    model = tiny_model("qwen", DTYPES["fp32"])
    _evaluator, pipe = build(model, RoundTripTokenizer("qwen"), arm)
    for key, value in agent0.items():
        setattr(pipe.config, key, value)
    pipe.run(fake_question(1))
    return pipe


# ── the plan ────────────────────────────────────────────────────────────────


def test_plan_accepts_the_sender_settings_with_content_matched_real_only():
    plan = make_plan({**BASE, "sender_tokens": 0})
    assert plan.config_name == TEXT and dict(plan.pipe_overrides) == {"agent0_max_new_tokens": 0}
    plan = make_plan({**BASE, "sender_tokens": 16, "sender_task": "count"})
    assert dict(plan.pipe_overrides) == {"agent0_max_new_tokens": 16, "agent0_task": "count"}
    assert make_plan({**BASE, "relay": "cache", "sender_tokens": 0}).config_name == REAL


@pytest.mark.parametrize("extra", [{"arm": "wrong", "sender_tokens": 0}, {"sender_system": "caps"},
                                   {"band": "middle", "band_op": "zero10"}, {"depth": 3}, {"compression": "kivi4"}])
def test_plan_still_refuses_everything_else_with_content_matched(extra):
    with pytest.raises(NotImplementedError):
        make_plan({**BASE, **extra})


# ── the pipeline ────────────────────────────────────────────────────────────


def test_cap_zero_text_stream_hands_the_receiver_the_sender_prompt_stream():
    text, cache = run(TEXT, agent0_max_new_tokens=0), run(REAL, agent0_max_new_tokens=0)
    assert text._run_trace[0]["gen_ids"] == [] and cache._run_trace[0]["gen_ids"] == []
    # the content-matching invariant: the receiver's stream is exactly what the cache holds, in both channels
    assert text.last_run_b1[1]["cache_len"] == cache.last_run_relay_lens[1]
    assert text.last_run_b1[1]["text_len"] == text.last_run_b1[1]["cache_len"]        # round-trips unchanged
    assert text.last_run_b1[1]["cache_len"] >= len(text._run_trace[0]["prompt_ids"])  # the sender's whole prompt is in it


def test_distractor_text_stream_matches_the_cache_arm_of_the_same_sender():
    kw = {"agent0_max_new_tokens": 16, "agent0_task": "count"}
    text, cache = run(TEXT, **kw), run(REAL, **kw)
    assert text._run_trace[0]["prompt_ids"] == cache._run_trace[0]["prompt_ids"]      # same swapped-question prompt
    standard = run(TEXT)
    assert text._run_trace[0]["prompt_ids"] != standard._run_trace[0]["prompt_ids"]   # and it is not the real question's prompt
    assert text.last_run_b1[1]["cache_len"] == cache.last_run_relay_lens[1]


def test_apply_plan_overrides_reaches_the_text_stream_pipeline():
    model = tiny_model("qwen", DTYPES["fp32"])
    _e, pipe = build(model, RoundTripTokenizer("qwen"), TEXT)
    apply_plan_overrides(pipe, make_plan({**BASE, "sender_tokens": 0}), model)
    pipe.run(fake_question(1))
    assert pipe._run_trace[0]["gen_ids"] == []
