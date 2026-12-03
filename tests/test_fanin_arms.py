"""harness/fanin_arms.py and the fan-in part of harness/condition_plan.py. Pure Python: no model."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.condition_plan import make_plan  # noqa: E402
from harness.fanin_arms import ALL_ARMS, FaninArm, fanin_arm  # noqa: E402


@pytest.mark.parametrize("arm, expected", [
    ("real", FaninArm("kv", "none", "all")),
    ("none", FaninArm("kv", "dropped", "all")),
    ("wrong", FaninArm("kv", "length_matched", "all")),
    ("zeroed", FaninArm("kv", "zeroed", "all")),
    ("random", FaninArm("kv", "random", "all")),
    ("shift_control", FaninArm("kv", "shift_control", "all")),
    ("one_child_wrong_c0", FaninArm("kv", "length_matched", 0)),
    ("one_child_wrong_c1", FaninArm("kv", "length_matched", 1)),
    ("one_child_none_c0", FaninArm("kv", "dropped", 0)),
    ("one_child_none_c1", FaninArm("kv", "dropped", 1)),
    ("reverse_merge", FaninArm("kv", "none", "all", reverse_merge=True)),
    ("fanin_text_ids", FaninArm("kv", "none", "all", token_stream=True)),
])
def test_fanin_arm_settings_of_every_kv_arm(arm, expected):
    assert fanin_arm(arm, "cache") == expected


def test_fanin_text_ids_is_a_cache_relay_arm_only_and_needs_no_donor_pool():
    assert fanin_arm("fanin_text_ids", "cache").token_stream and not fanin_arm("fanin_text_ids", "cache").needs_donor_pool
    with pytest.raises(NotImplementedError):
        fanin_arm("fanin_text_ids", "text")


def test_fanin_arm_text_relay_is_the_real_arm_only():
    assert fanin_arm("real", "text") == FaninArm("text", "none")
    with pytest.raises(NotImplementedError, match="relay=text"):
        fanin_arm("wrong", "text")


def test_fanin_arm_unknown_arm_raises_and_lists_the_arms():
    with pytest.raises(NotImplementedError, match="ring"):
        fanin_arm("ring", "cache")
    assert set(ALL_ARMS) >= {"real", "one_child_wrong_c0", "one_child_none_c1", "reverse_merge"}


@pytest.mark.parametrize("name", ["aggregator_only", "length_matched", "one_child_wrong", "one_child_none"])
def test_the_names_that_were_dropped_from_the_matrix_no_longer_exist(name):
    with pytest.raises(NotImplementedError, match=name):
        fanin_arm(name, "cache")


def test_needs_donor_pool_only_for_the_donor_arms():
    donor_arms = {arm for arm in ALL_ARMS if fanin_arm(arm, "cache").needs_donor_pool}
    assert donor_arms == {"wrong", "shift_control", "one_child_wrong_c0", "one_child_wrong_c1"}


def fanin_params(**changes):
    base = {"model": "Qwen/Qwen2.5-7B-Instruct", "dataset": "hotpotqa", "layout": "fanin", "relay": "cache",
            "arm": "real", "prompt_template": "v2_neutral_b", "max_new_tokens": 128, "few_shot": 0}
    base.update(changes)
    return base


@pytest.mark.parametrize("arm", ["real", "none", "wrong", "zeroed", "random", "one_child_wrong_c0", "one_child_wrong_c1",
                                 "one_child_none_c0", "one_child_none_c1", "shift_control", "reverse_merge", "fanin_text_ids"])
def test_make_plan_accepts_every_fanin_arm(arm):
    plan = make_plan(fanin_params(arm=arm))
    assert plan.layout == "fanin" and plan.fanin == fanin_arm(arm, "cache")
    assert plan.needs_donor_pool == plan.fanin.needs_donor_pool
    assert (plan.dataset, plan.d4_wording, plan.max_new_tokens, plan.b1) == ("hotpotqa", "b1", 128, False)


def test_make_plan_names_differ_per_arm():
    names = {make_plan(fanin_params(arm=arm)).config_name for arm in ALL_ARMS}
    assert len(names) == len(ALL_ARMS)


def test_make_plan_fanin_text_relay():
    plan = make_plan(fanin_params(relay="text"))
    assert plan.fanin == FaninArm("text", "none") and plan.config_name == "fanin_text_real"


@pytest.mark.parametrize("changes, message", [
    ({"dataset": "2wiki"}, "HotpotQA only"),
    ({"hidden_gold": 0}, "hidden_gold"),
    ({"hidden_gold": "all_passages"}, "hidden_gold"),
    ({"content_matched": True}, "content_matched"),
    ({"frac_zeroed": 0.1}, "frac_zeroed"),
    ({"relay": "text", "arm": "wrong"}, "relay=text"),
    ({"arm": "ring"}, "ring"),
    ({"thinking": True}, "thinking"),
])
def test_make_plan_refuses_what_the_fanin_does_not_have(changes, message):
    with pytest.raises(NotImplementedError, match=message):
        make_plan(fanin_params(**changes))
