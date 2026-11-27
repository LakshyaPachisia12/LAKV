"""The receiver prompts must say nothing that is false (or misleading) in any arm: real, none, dropped, wrong, zeroed, random, the two
fillers, and the text arms. harness/prompt_truth.py splits a prompt into sentences and checks each against the arm's facts; the
tests below run it on the three wordings and on the prompts the pipelines of every arm actually hold. CPU only, tiny model."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, TemplateTokenizer  # noqa: E402
from harness.arm_parity import make_tiny_model  # noqa: E402
from harness.prompt_truth import (  # noqa: E402
    ARM_FACTS,
    ASSERTION,
    CONDITIONAL,
    INSTRUCTION,
    MODAL,
    ROLE,
    UNKNOWN,
    check_prompt,
    misleading,
    sentence_kind,
    split_sentences,
    strictly_true,
)
from lakv.evaluator import Evaluator  # noqa: E402
from lakv.pipeline import PROMPT_SETS, neutral_prompt_set  # noqa: E402
from lakv.protocol import ProtocolSwitches  # noqa: E402

ALL_ARMS = list(ARM_FACTS)
WRONG_ARMS = ["wrong", "text_wrong"]
RECEIVER_HOPS = (1, 2)


def receiver_prompts(prompt_set):
    return [PROMPT_SETS[prompt_set][hop] for hop in RECEIVER_HOPS]


# ── the pieces ──────────────────────────────────────────────────────────────

def test_split_sentences_splits_after_full_stops_and_keeps_the_format_line_whole():
    prompt = "You are a verifier. Output exactly one line in this format: The answer is: <answer>. Do not explain."
    assert split_sentences(prompt) == ["You are a verifier.",
                                       "Output exactly one line in this format: The answer is: <answer>.",
                                       "Do not explain."]
    assert split_sentences("   ") == []


@pytest.mark.parametrize("sentence, kind", [
    ("You are a verification agent working on the question below.", ROLE),
    ("Your context may or may not include earlier work by another agent.", MODAL),
    ("If it does, check that work against whatever evidence you have.", CONDITIONAL),
    ("Then state your answer to the question explicitly.", INSTRUCTION),
    ("Output exactly one line in this format: The answer is: <answer>.", INSTRUCTION),
    ("Do not add explanation or any other text.", INSTRUCTION),
    ("You have access to a prior agent's draft answer and reasoning in your context.", ASSERTION),
    ("The answer should be a short word or phrase copied from the context, not a full sentence.", ASSERTION),
    ("Check whether the draft answer is directly supported by the context passages given.", ASSERTION),
    ("Something nobody classified.", UNKNOWN),
])
def test_sentence_kind(sentence, kind):
    assert sentence_kind(sentence) == kind


def test_an_assertion_is_true_only_where_readable_earlier_work_about_this_question_is_in_the_context():
    true_arms = [arm for arm in ALL_ARMS if strictly_true(ASSERTION, arm)]
    assert set(true_arms) == {"real", "text_real"}


def test_modal_conditional_role_and_instruction_sentences_are_true_in_every_arm():
    for kind in (MODAL, CONDITIONAL, ROLE, INSTRUCTION):
        assert all(strictly_true(kind, arm) for arm in ALL_ARMS)


def test_a_sentence_that_names_the_topic_is_misleading_only_where_the_earlier_work_is_about_another_question():
    sentence = "Your context may or may not include earlier work on this question by another agent."
    assert [arm for arm in ALL_ARMS if misleading(sentence, MODAL, arm)] == WRONG_ARMS
    assert not misleading("Your context may or may not include earlier work by another agent.", MODAL, "wrong")
    assert not misleading("You have earlier work on this question.", ASSERTION, "wrong")


def test_check_prompt_reports_unknown_false_and_misleading_sentences_separately():
    report = check_prompt("You are a verifier. Something odd. You have access to a prior agent's draft in your context.",
                          ["real", "none"])
    assert report["unknown"] == ["Something odd."]
    assert [row["sentence"] for row in report["false"]] == ["You have access to a prior agent's draft in your context."]
    assert report["false"][0]["false_in"] == ["none"]
    assert report["misleading"] == []


# ── the three wordings ──────────────────────────────────────────────────────

def test_the_original_receiver_prompts_assert_things_that_are_false_in_most_arms():
    for prompt in receiver_prompts("hotpotqa"):
        report = check_prompt(prompt, ALL_ARMS)
        assert report["unknown"] == []
        false_arms = {arm for row in report["false"] for arm in row["false_in"]}
        assert false_arms == set(ALL_ARMS) - {"real", "text_real"}


def test_the_approved_neutral_wording_is_strictly_true_in_every_arm_but_misleading_in_the_wrong_arms():
    found = False
    for prompt in receiver_prompts("hotpotqa_neutral"):
        report = check_prompt(prompt, ALL_ARMS)
        assert report["unknown"] == [] and report["false"] == []
        for row in report["misleading"]:
            found = True
            assert row["misleading_in"] == WRONG_ARMS
            assert "on this question" in row["sentence"]
    assert found, "the Verifier's 'earlier work on this question' is expected to be flagged"


@pytest.mark.parametrize("wording", ["neutral_b1", "neutral_b1_explicit"])
def test_the_proposed_wordings_are_true_and_not_misleading_in_every_arm(wording):
    for prompt in receiver_prompts(f"hotpotqa_{wording}"):
        report = check_prompt(prompt, ALL_ARMS)
        assert report["unknown"] == [], report["unknown"]
        assert report["false"] == [] and report["misleading"] == []
        kinds = {row["kind"] for row in report["rows"]}
        assert ASSERTION not in kinds


def test_the_b1_wording_differs_from_the_approved_one_only_in_the_verifier_sentence_about_earlier_work():
    approved = PROMPT_SETS["hotpotqa_neutral"]
    proposed = PROMPT_SETS["hotpotqa_neutral_b1"]
    assert proposed[0] == approved[0] and proposed[2] == approved[2]
    assert proposed[1] == approved[1].replace("earlier work on this question by", "earlier work by")


def test_the_proposed_sets_are_not_the_default_and_the_wording_is_checked():
    assert ProtocolSwitches().d4_wording == "neutral"
    assert neutral_prompt_set("hotpotqa") == PROMPT_SETS["hotpotqa_neutral"]
    assert neutral_prompt_set("hotpotqa", "b1") == PROMPT_SETS["hotpotqa_neutral_b1"]
    assert neutral_prompt_set("2wikimultihopqa", "b1_explicit") == PROMPT_SETS["hotpotqa_neutral_b1_explicit"]
    with pytest.raises(ValueError, match="d4_wording"):
        neutral_prompt_set("hotpotqa", "loud")


def test_the_wording_switch_is_resolved_validated_and_not_in_the_v2_bundle():
    from lakv.protocol import V2_BUNDLE, resolve_switches

    assert "d4_wording" not in V2_BUNDLE
    assert resolve_switches("v2", {}).d4_wording == "neutral"
    assert resolve_switches("v1", {"d4_wording": "b1"}).enabled() == ["d4_wording"]
    with pytest.raises(ValueError, match="d4_wording"):
        resolve_switches("v1", {"d4_wording": "loud"})


# ── the prompts the pipelines of every arm actually hold ────────────────────

ARM_CONFIGS = {
    "real": "A_nopass",
    "none": "A_nopass_audit_dropped",
    "zeroed": "A_nopass_audit_zeroed",
    "random": "A_nopass_audit_random",
    "wrong": "A_nopass_audit_length_matched",
    "filler_a": "A_nopass_audit_filler_a",
    "filler_b": "A_nopass_audit_filler_b",
    "text_real": "text_agent_nopass",
    "stream_text_real": "A_nopass_text",
    "stream_text_wrong": "A_nopass_text_audit_length_matched",
}


def build_receiver_prompts(config_name, wording):
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    switches = ProtocolSwitches(fix_d4=True, d4_wording=wording, fix_d2=True, fix_d3=True, b1=True)
    evaluator = Evaluator(model, TemplateTokenizer("qwen"), device="cpu", switches=switches)
    donor_sources = {("A_nopass", "length_matched"): object()}
    pipe, _kind = evaluator._build_pipeline(config_name, None, dataset="hotpotqa", greedy=True,
                                            donor_sources=donor_sources)
    return [pipe.config.system_prompts[hop] for hop in RECEIVER_HOPS]


@pytest.mark.parametrize("wording", ["neutral", "b1", "b1_explicit"])
@pytest.mark.parametrize("arm", list(ARM_CONFIGS))
def test_every_arms_pipeline_holds_the_same_receiver_prompts_as_the_chosen_wording(arm, wording):
    held = build_receiver_prompts(ARM_CONFIGS[arm], wording)
    set_name = "hotpotqa_neutral" if wording == "neutral" else f"hotpotqa_neutral_{wording}"
    assert held == receiver_prompts(set_name)


@pytest.mark.parametrize("arm", list(ARM_CONFIGS))
def test_the_prompts_every_arm_holds_under_the_proposed_wording_say_nothing_false_or_misleading(arm):
    for wording in ("b1", "b1_explicit"):
        for prompt in build_receiver_prompts(ARM_CONFIGS[arm], wording):
            report = check_prompt(prompt, ALL_ARMS)
            assert report["unknown"] == [] and report["false"] == [] and report["misleading"] == []
