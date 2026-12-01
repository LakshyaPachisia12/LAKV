"""harness/condition_plan.py: each condition becomes the right harness config, or raises. No torch model, no data."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "search"))

from harness.condition_plan import TEMPLATE_WORDINGS, has_damage, make_plan, whole_percent  # noqa: E402
from harness.prompt_truth import ARM_FACTS, check_prompt  # noqa: E402
from hp_common import scored_only, unsupported_reason  # noqa: E402
from lakv.pipeline import neutral_prompt_set  # noqa: E402


def params(**changes):
    base = {"model": "Qwen/Qwen2.5-7B-Instruct", "dataset": "hotpotqa", "layout": "chain", "relay": "cache",
            "arm": "real", "prompt_template": "v2_neutral_b", "max_new_tokens": 512, "few_shot": 0}
    base.update(changes)
    return base


@pytest.mark.parametrize("changes, config_name", [
    ({}, "A_nopass"),
    ({"model": "meta-llama/Llama-3.1-8B-Instruct"}, "A_nopass"),
    ({"arm": "none"}, "A_nopass_audit_dropped"),
    ({"arm": "wrong"}, "A_nopass_audit_length_matched"),
    ({"arm": "zeroed"}, "A_nopass_audit_zeroed"),
    ({"arm": "random"}, "A_nopass_audit_random"),
    ({"relay": "text"}, "text_agent_nopass"),
    ({"content_matched": True}, "A_nopass"),
    ({"content_matched": True, "relay": "text"}, "A_nopass_text"),
    ({"content_matched": True, "arm": "wrong"}, "A_nopass_audit_length_matched"),
    ({"content_matched": True, "arm": "wrong", "relay": "text"}, "A_nopass_text_audit_length_matched"),
    ({"frac_zeroed": 0.0, "mask_damaged": True}, "A_nopass"),
    ({"frac_zeroed": 0.05, "mask_damaged": False}, "A_nopass_audit_real_fill5"),
    ({"frac_zeroed": 0.05, "mask_damaged": True}, "A_nopass_audit_real_fill5_maskzero"),
    ({"hidden_gold": "all_passages"}, "A_nopass"),
    ({"hidden_gold": "all_passages", "arm": "wrong"}, "A_nopass_audit_length_matched"),
    ({"hidden_gold": 0}, "A"),
    ({"hidden_gold": 0, "arm": "wrong"}, "A_audit_length_matched"),
    ({"hidden_gold": 1}, "A_hidegold1"),
    ({"hidden_gold": 1, "arm": "wrong"}, "A_hidegold1_audit_length_matched"),
    ({"hidden_gold": 2, "arm": "wrong"}, "A_hidegold2_audit_length_matched"),
    ({"hidden_gold": 2, "arm": "none"}, "A_hidegold2_audit_dropped"),
])
def test_supported_conditions_map_to_the_expected_config(changes, config_name):
    plan = make_plan(params(**changes))
    assert plan.config_name == config_name
    assert plan.needs_donor_pool == (changes.get("arm") == "wrong")
    assert plan.b1 == changes.get("content_matched", False)


def test_dataset_template_and_budget_are_passed_on():
    plan = make_plan(params(dataset="2wiki", prompt_template="v2_neutral_c", max_new_tokens=384))
    assert (plan.dataset, plan.d4_wording, plan.max_new_tokens) == ("2wikimultihopqa", "b1_explicit", 384)


@pytest.mark.parametrize("changes, message", [
    ({"pad_len": 4}, "pad_len"),
    ({"layout": "fanin"}, "fanin"),
    ({"layout": "fanin", "arm": "one_child_wrong"}, "one_child_wrong"),
    ({"layout": "delegation"}, "delegation"),
    ({"layout": "ring"}, "ring"),
    ({"arm": "length_matched"}, "length_matched"),
    ({"dataset": "gsm8k"}, "gsm8k"),
    ({"dataset": "longctx"}, "longctx"),
    ({"dataset": "squad"}, "squad"),
    ({"prompt_template": "other"}, "other"),
    ({"prompt_template": "v2_neutral_a"}, "v2_neutral_a"),
    ({"few_shot": 1}, "few_shot"),
    ({"thinking": True}, "thinking"),
    ({"frac_zeroed": 0.005}, "frac_zeroed"),
    ({"frac_zeroed": 0.1, "arm": "wrong"}, "frac_zeroed"),
    ({"hidden_gold": "all"}, "hidden_gold"),
    ({"hidden_gold": 3}, "hidden_gold"),
    ({"hidden_gold": 1, "arm": "zeroed"}, "hidden_gold"),
    ({"hidden_gold": 1, "relay": "text"}, "hidden_gold"),
    ({"relay": "text", "arm": "wrong"}, "content_matched"),
    ({"content_matched": True, "arm": "none"}, "content_matched"),
    ({"content_matched": True, "hidden_gold": 1}, "content_matched"),
])
def test_unsupported_conditions_raise_and_say_why(changes, message):
    with pytest.raises(NotImplementedError, match=message):
        make_plan(params(**changes))
    assert message in unsupported_reason(params(**changes))


def test_supported_conditions_have_no_unsupported_reason():
    assert unsupported_reason(params()) is None


@pytest.mark.parametrize("budget", [0, -1, 1.5, True, "512"])
def test_bad_token_budgets_are_errors(budget):
    with pytest.raises(ValueError, match="max_new_tokens"):
        make_plan(params(max_new_tokens=budget))


def test_missing_keys_and_a_bad_relay_are_errors():
    incomplete = params()
    del incomplete["prompt_template"]
    with pytest.raises(ValueError, match="prompt_template"):
        make_plan(incomplete)
    with pytest.raises(ValueError, match="relay"):
        make_plan(params(relay="carrier pigeon"))


def test_whole_percent_and_has_damage():
    assert [whole_percent(fraction) for fraction in (0.05, 0.1, 0.2, 0.4)] == [5, 10, 20, 40]
    assert not has_damage({"frac_zeroed": 0.0, "mask_damaged": True})
    assert has_damage({"frac_zeroed": 0.05})


def test_scored_only_keeps_zeros_and_drops_none():
    assert scored_only([1, None, 0]) == [1, 0]


@pytest.mark.parametrize("template", sorted(TEMPLATE_WORDINGS))
@pytest.mark.parametrize("dataset", ["hotpotqa", "2wikimultihopqa"])
def test_no_receiver_sentence_of_any_template_is_false_or_misleading_in_any_arm(template, dataset):
    for prompt in neutral_prompt_set(dataset, TEMPLATE_WORDINGS[template])[1:]:
        report = check_prompt(prompt, list(ARM_FACTS))
        assert report["unknown"] == []
        assert report["false"] == []
        assert report["misleading"] == []
