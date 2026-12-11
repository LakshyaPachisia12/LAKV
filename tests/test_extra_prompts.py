"""lakv/extra_prompts.py: the neutral prompt sets of QuALITY and GSM8K are registered and true in every arm."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.prompt_truth import check_prompt  # noqa: E402
from lakv.extra_prompts import extra_prompt_sets  # noqa: E402
from lakv.pipeline import PROMPT_SETS, neutral_prompt_set  # noqa: E402

ARMS = ["real", "none", "wrong", "zeroed", "random", "text_real", "text_wrong"]
KEYS = [f"{dataset}{suffix}" for dataset in ("quality", "gsm8k", "mmlupro") for suffix in ("_neutral", "_neutral_b1", "_neutral_b1_explicit")]


def test_extra_prompt_sets_make_three_prompts_for_every_dataset_and_wording():
    sets = extra_prompt_sets("REASONER")
    assert set(sets) == set(KEYS) | {"quality", "mmlupro"}
    assert all(len(prompts) == 3 for prompts in sets.values())


def test_the_sets_are_registered_in_the_pipelines_prompt_sets():
    for key in KEYS + ["quality"]:
        assert key in PROMPT_SETS
    assert PROMPT_SETS["gsm8k"][0] == PROMPT_SETS["gsm8k_neutral"][0] != ""


@pytest.mark.parametrize("dataset", ["quality", "gsm8k"])
@pytest.mark.parametrize("wording", ["neutral", "b1", "b1_explicit"])
def test_neutral_prompt_set_finds_the_set_and_the_first_agent_is_the_same_in_every_wording(dataset, wording):
    prompts = neutral_prompt_set(dataset, wording)
    assert len(prompts) == 3 and prompts[0] == neutral_prompt_set(dataset, "b1")[0]


def test_the_original_gsm8k_prompts_are_unchanged():
    assert "You have access to a prior agent's reasoning in your context." in PROMPT_SETS["gsm8k"][1]


@pytest.mark.parametrize("dataset", ["quality", "gsm8k"])
@pytest.mark.parametrize("wording", ["b1", "b1_explicit"])
@pytest.mark.parametrize("agent", [1, 2])
def test_every_sentence_of_a_receiver_prompt_is_true_in_every_arm(dataset, wording, agent):
    report = check_prompt(neutral_prompt_set(dataset, wording)[agent], ARMS)
    assert report["unknown"] == [] and report["false"] == [] and report["misleading"] == []


@pytest.mark.parametrize("dataset", ["quality", "gsm8k"])
def test_the_approved_wording_has_no_unknown_or_false_sentence(dataset):
    for agent in (1, 2):
        report = check_prompt(neutral_prompt_set(dataset, "neutral")[agent], ARMS)
        assert report["unknown"] == [] and report["false"] == []


def test_quality_prompts_ask_for_a_letter_and_gsm8k_prompts_for_a_number():
    assert "letter" in neutral_prompt_set("quality", "b1")[2] and "A, B, C or D" in neutral_prompt_set("quality", "b1")[2]
    assert "<number>" in neutral_prompt_set("gsm8k", "b1")[2]
