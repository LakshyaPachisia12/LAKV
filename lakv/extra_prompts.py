"""Neutral (protocol v2, D4) prompt sets for QuALITY, GSM8K and MMLU-Pro: every sentence is true in every arm.

The first agent always has the whole question, so its prompt is the same in every arm. The verifier and the final agent
make no claim about what their context holds ("may or may not include earlier work"). Wordings, as in lakv/pipeline.py:
- "neutral": the approved HotpotQA wording ("earlier work on this question"). Not used by the matrix.
- "b1": drops "on this question", so no arm is told that its earlier context is about this question.
- "b1_explicit": says openly that earlier work may not be about the question.
Arms are compared only within one wording. Used by lakv/pipeline.py (PROMPT_SETS) and tested in tests/test_extra_prompts.py.
"""

from typing import Dict, List

QUALITY_READER = (
    "You are a careful reading-comprehension assistant. Read the article and the question with its lettered options, "
    "identify the sentence(s) in the article that settle which option is correct, and state a draft answer (the letter of "
    "the option) with a brief justification quoting the supporting sentence(s). Before stating your answer, first quote "
    "the exact sentence(s) from the article word-for-word, so you don't rely on a misremembered or paraphrased detail."
)

# What each wording says about earlier work, for a verifier and for a final agent.
VERIFIER_CONTEXT = {
    "neutral": ("Your context may or may not include earlier work on this question by another agent. If it does, {check}"),
    "b1": ("Your context may or may not include earlier work by another agent. If it does, {check}"),
    "b1_explicit": ("Your context may or may not include earlier work by another agent, and any earlier work in it may or "
                    "may not be about the question below. If it does include earlier work about the question below, "
                    "{check}"),
}
FINAL_CONTEXT = {
    "neutral": "Your context may or may not include earlier reasoning by other agents.",
    "b1": "Your context may or may not include earlier reasoning by other agents.",
    "b1_explicit": ("Your context may or may not include earlier reasoning by other agents, and any such reasoning may or "
                    "may not be about the question below."),
}

QUALITY_CHECK = "check that work against whatever evidence you have and correct it if it is not supported."
QUALITY_VERIFIER_END = " Then state your answer to the question explicitly as the letter of one option."
QUALITY_FINAL_FORMAT = (" Output exactly one line in this format: The answer is: <letter>. The answer should be one "
                        "letter: A, B, C or D. Do not add explanation or any other text.")

GSM8K_CHECK = ("go through each step of that work, check the arithmetic carefully, and recompute any step that is wrong "
               "or incomplete.")
GSM8K_VERIFIER_END = " Then state your final answer to the question explicitly as a number."
GSM8K_FINAL_FORMAT = (" Output exactly one line in this format: The answer is <number>. Do not add explanation, units, or "
                      "any other text.")

MMLU_PRO_REASONER = (
    "You are a careful problem-solving assistant. Read the multiple-choice question and all of its lettered options, "
    "reason through it step by step, and state a draft answer (the letter of one option) with a brief justification."
)
MMLU_PRO_CHECK = ("go through that reasoning step by step, check it against the question and the options, and correct any "
                  "step that is wrong or incomplete.")
MMLU_PRO_VERIFIER_END = " Then state your answer to the question explicitly as the letter of one option."
MMLU_PRO_FINAL_FORMAT = (" Output exactly one line in this format: The answer is: <letter>. The answer should be one "
                         "letter from A to J. Do not add explanation or any other text.")

VERIFIER_OPENING = "You are a verification agent working on the question below. "
FINAL_OPENING = "You are the final answer agent for the question below. "


def neutral_set(reasoner: str, check: str, verifier_end: str, final_format: str, wording: str) -> List[str]:
    verifier = VERIFIER_OPENING + VERIFIER_CONTEXT[wording].format(check=check) + verifier_end
    final = FINAL_OPENING + FINAL_CONTEXT[wording] + final_format
    return [reasoner, verifier, final]


def extra_prompt_sets(gsm8k_reasoner: str) -> Dict[str, List[str]]:
    """Every extra set, by PROMPT_SETS key. gsm8k_reasoner is the existing GSM8K first-agent prompt, reused unchanged."""
    sets: Dict[str, List[str]] = {}
    for wording in VERIFIER_CONTEXT:
        suffix = "_neutral" if wording == "neutral" else f"_neutral_{wording}"
        sets["quality" + suffix] = neutral_set(QUALITY_READER, QUALITY_CHECK, QUALITY_VERIFIER_END,
                                               QUALITY_FINAL_FORMAT, wording)
        sets["gsm8k" + suffix] = neutral_set(gsm8k_reasoner, GSM8K_CHECK, GSM8K_VERIFIER_END, GSM8K_FINAL_FORMAT, wording)
        sets["mmlupro" + suffix] = neutral_set(MMLU_PRO_REASONER, MMLU_PRO_CHECK, MMLU_PRO_VERIFIER_END,
                                               MMLU_PRO_FINAL_FORMAT, wording)
    sets["quality"] = sets["quality_neutral"]   # QuALITY has no non-neutral set: the base key must exist for the pipelines
    sets["mmlupro"] = sets["mmlupro_neutral"]   # the same for MMLU-Pro
    return sets
