"""Truth test of the receiver prompts over every arm (docs/PROTOCOL_V2.md, section 6, point 11; tests/test_prompt_truth.py).

A receiver prompt is shared by all arms, so each of its sentences must be true in every arm. This module splits a prompt into
sentences, gives each a kind, and checks it against the facts of each arm.

Kinds of sentence:
- role         "You are a ...": describes the agent; true.
- instruction  "Then state ...", "Output ...", "The answer should ...", "Do not ...": no truth value.
- modal        "... may or may not ...": a possibility; true in every arm, even when the thing is absent.
- conditional  "If it does, ...": true in every arm (vacuously when the condition fails).
- assertion    states what the context holds ("You have access to a prior agent's draft", "copied from the context", ...): true
               only in an arm whose context really holds readable earlier work about this question.
A sentence of no known kind is reported, so a new wording cannot slip in unchecked.

Two things are tested, not one. Strict truth: an assertion is false in an arm without readable earlier work about this question.
Misleading: a modal or conditional sentence that names the topic ("earlier work on this question") is literally true when the
work is absent, but in an arm whose context holds earlier work about ANOTHER question it suggests that work is about this one.
"""

import re
from typing import Dict, List

# What each arm puts in front of the receiver. earlier_work_readable: readable earlier work is in the context (as cache or text).
# about_this_question: that work belongs to the question being answered.
ARM_FACTS: Dict[str, Dict[str, bool]] = {
    "real":        {"earlier_work_readable": True,  "about_this_question": True},
    "none":        {"earlier_work_readable": False, "about_this_question": False},
    "dropped":     {"earlier_work_readable": False, "about_this_question": False},
    "wrong":       {"earlier_work_readable": True,  "about_this_question": False},
    "zeroed":      {"earlier_work_readable": False, "about_this_question": False},
    "random":      {"earlier_work_readable": False, "about_this_question": False},
    "filler_a":    {"earlier_work_readable": False, "about_this_question": False},
    "filler_b":    {"earlier_work_readable": False, "about_this_question": False},
    "text_real":   {"earlier_work_readable": True,  "about_this_question": True},
    "text_wrong":  {"earlier_work_readable": True,  "about_this_question": False},
}

ROLE = "role"
INSTRUCTION = "instruction"
MODAL = "modal"
CONDITIONAL = "conditional"
ASSERTION = "assertion"
UNKNOWN = "unknown"

ASSERTION_PATTERNS = [r"\bYou have\b", r"\bin your context\b", r"prior agent", r"copied from the context",
                      r"supported by the context", r"context passages given", r"\bwere added\b"]
INSTRUCTION_STARTS = ("Then ", "Output ", "The answer should", "Do not", "Check ", "State ", "Read ")
TOPIC_PATTERN = re.compile(r"earlier (work|reasoning)\b[^.]*?\bon this question", re.I)


def split_sentences(prompt: str) -> List[str]:
    """Sentences of a prompt, split after a full stop, question mark or exclamation mark (the prompts have no abbreviations)."""
    parts = re.split(r"(?<=[.?!])\s+", prompt.strip())
    return [part.strip() for part in parts if part.strip()]


def sentence_kind(sentence: str) -> str:
    """The kind of one sentence (see the module docstring); UNKNOWN when no rule applies."""
    for pattern in ASSERTION_PATTERNS:
        if re.search(pattern, sentence) and "may or may not" not in sentence and not sentence.startswith("If "):
            return ASSERTION
    if "may or may not" in sentence:
        return MODAL
    if sentence.startswith("If "):
        return CONDITIONAL
    if sentence.startswith(INSTRUCTION_STARTS):
        return INSTRUCTION
    if sentence.startswith("You are "):
        return ROLE
    return UNKNOWN


def strictly_true(kind: str, arm: str) -> bool:
    """Is a sentence of this kind true in this arm? Assertions need readable earlier work about this question."""
    facts = ARM_FACTS[arm]
    if kind == ASSERTION:
        return facts["earlier_work_readable"] and facts["about_this_question"]
    return True


def misleading(sentence: str, kind: str, arm: str) -> bool:
    """A modal or conditional sentence that names the topic, in an arm whose earlier work is about another question."""
    facts = ARM_FACTS[arm]
    names_topic = bool(TOPIC_PATTERN.search(sentence))
    return kind in (MODAL, CONDITIONAL) and names_topic and facts["earlier_work_readable"] and not facts["about_this_question"]


def check_prompt(prompt: str, arms: List[str]) -> Dict[str, object]:
    """Per sentence its kind, the arms where it is false, and the arms where it is misleading. No arm list entry is skipped."""
    rows = []
    for sentence in split_sentences(prompt):
        kind = sentence_kind(sentence)
        false_in = [arm for arm in arms if kind != UNKNOWN and not strictly_true(kind, arm)]
        misleading_in = [arm for arm in arms if misleading(sentence, kind, arm)]
        rows.append({"sentence": sentence, "kind": kind, "false_in": false_in, "misleading_in": misleading_in})
    return {"rows": rows,
            "unknown": [row["sentence"] for row in rows if row["kind"] == UNKNOWN],
            "false": [row for row in rows if row["false_in"]],
            "misleading": [row for row in rows if row["misleading_in"]]}
