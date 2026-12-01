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
    ("aggregator_only", FaninArm("kv", "dropped", "all")),
    ("wrong", FaninArm("kv", "length_matched", "all")),
    ("length_matched", FaninArm("kv", "length_matched", "all")),
    ("zeroed", FaninArm("kv", "zeroed", "all")),
    ("random", FaninArm("kv", "random", "all")),
    ("shift_control", FaninArm("kv", "shift_control", "all")),
    ("one_child_wrong", FaninArm("kv", "length_matched", -1)),
    ("one_child_none", FaninArm("kv", "dropped", -1)),
    ("reverse_merge", FaninArm("kv", "none", "all", reverse_merge=True)),
])
def test_fanin_arm_settings_of_every_kv_arm(arm, expected):
    assert fanin_arm(arm, "cache") == expected


@pytest.mark.parametrize("arm", ["one_child_wrong", "one_child_none"])
@pytest.mark.parametrize("child", [0, 1])
def test_fanin_arm_one_child_arms_take_the_replaced_child(arm, child):
    assert fanin_arm(arm, "cache", replaced_child=child).child_idx == child


def test_fanin_arm_replaced_child_is_ignored_by_arms_that_touch_every_child():
    assert fanin_arm("zeroed", "cache", replaced_child=0).child_idx == "all"


def test_fanin_arm_text_relay_is_the_real_arm_only():
    assert fanin_arm("real", "text") == FaninArm("text", "none")
    with pytest.raises(NotImplementedError, match="relay=text"):
        fanin_arm("wrong", "text")


def test_fanin_arm_unknown_arm_raises_and_lists_the_arms():
    with pytest.raises(NotImplementedError, match="ring"):
        fanin_arm("ring", "cache")
    assert set(ALL_ARMS) >= {"real", "one_child_wrong", "reverse_merge", "aggregator_only"}


def test_needs_donor_pool_only_for_the_donor_arms():
    donor_arms = {arm for arm in ALL_ARMS if fanin_arm(arm, "cache").needs_donor_pool}
    assert donor_arms == {"wrong", "length_matched", "shift_control", "one_child_wrong"}


def fanin_params(**changes):
    base = {"model": "Qwen/Qwen2.5-7B-Instruct", "dataset": "hotpotqa", "layout": "fanin", "relay": "cache",
            "arm": "real", "prompt_template": "v2_neutral_b", "max_new_tokens": 128, "few_shot": 0}
    base.update(changes)
    return base


@pytest.mark.parametrize("arm", ["real", "none", "wrong", "zeroed", "random", "one_child_wrong", "one_child_none",
                                 "length_matched", "shift_control", "reverse_merge", "aggregator_only"])
def test_make_plan_accepts_every_fanin_arm(arm):
    plan = make_plan(fanin_params(arm=arm))
    assert plan.layout == "fanin" and plan.fanin == fanin_arm(arm, "cache")
    assert plan.needs_donor_pool == plan.fanin.needs_donor_pool
    assert (plan.dataset, plan.d4_wording, plan.max_new_tokens, plan.b1) == ("hotpotqa", "b1", 128, False)


def test_make_plan_names_differ_per_arm_and_per_replaced_child():
    names = {make_plan(fanin_params(arm=arm)).config_name for arm in ALL_ARMS}
    assert len(names) == len(ALL_ARMS)
    first = make_plan(fanin_params(arm="one_child_wrong", replaced_child=0)).config_name
    second = make_plan(fanin_params(arm="one_child_wrong", replaced_child=1)).config_name
    assert first != second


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


def test_make_plan_rejects_a_replaced_child_that_is_not_an_integer():
    with pytest.raises(ValueError, match="replaced_child"):
        make_plan(fanin_params(arm="one_child_wrong", replaced_child="first"))
