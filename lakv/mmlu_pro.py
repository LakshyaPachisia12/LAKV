"""MMLU-Pro (TIGER-Lab/MMLU-Pro) for Wave C: loader, exact A-J grading and the fan-in prompts. No torch, no model.

Only items with exactly 10 options are used (9,981 of the 12,032 test items), so every question is 10-way and the fan-in
can give child 0 the options A-E and child 1 the options F-J. The raw split is sorted by category (the first 300 items are
all "business"), so the items are put in question_id order and shuffled once with a fixed seed: the test (first 300),
donor (next 100) and later splits each mix the categories. The chain and the fan-in read the same items in the same order.

There are no passages. The chain's question holds the stem and all ten options. The fan-in's aggregator holds the stem
only, so the options can reach it only through the children.
"""

import functools
import random
import re
from typing import List, Optional

HF_ID = "TIGER-Lab/MMLU-Pro"
HF_SPLIT = "test"          # "validation" is the 70 few-shot examples
ORDER_SEED = 20261211
LETTERS = "ABCDEFGHIJ"
N_OPTIONS = len(LETTERS)


def option_lines(options) -> List[str]:
    return [f"{letter}. {str(option).strip()}" for letter, option in zip(LETTERS, options)]


def mmlu_pro_items(records, seed: int = ORDER_SEED) -> List[dict]:
    """The 10-option records in the fixed shuffled order, as {stem, options, answer, category, mmlu_question_id}.

    Raises if a record's letter and index disagree, rather than grading against a doubtful gold."""
    kept = sorted((r for r in records if len(r["options"]) == N_OPTIONS), key=lambda r: int(r["question_id"]))
    items = []
    for record in kept:
        answer = str(record["answer"]).strip()
        if answer != LETTERS[int(record["answer_index"])]:
            raise ValueError(f"MMLU-Pro question {record['question_id']}: answer {answer!r} != index {record['answer_index']}")
        items.append({"stem": str(record["question"]).strip(), "options": option_lines(record["options"]), "answer": answer,
                      "category": record["category"], "mmlu_question_id": int(record["question_id"])})
    random.Random(seed).shuffle(items)
    return items


@functools.lru_cache(maxsize=1)
def _load_items() -> tuple:
    from datasets import load_dataset
    return tuple(mmlu_pro_items(load_dataset(HF_ID)[HF_SPLIT]))


def chain_sample(item: dict) -> dict:
    """What the chain reads: every agent sees the stem and all ten options."""
    question = f"Question: {item['stem']}\n\nOptions:\n" + "\n".join(item["options"])
    return {"question": question, "answer": item["answer"], "category": item["category"],
            "mmlu_question_id": item["mmlu_question_id"]}


def structured_sample(item: dict) -> dict:
    """What the fan-in reads: the stem as the question, the ten option lines as the pieces that are split."""
    return {"question": item["stem"], "answer": item["answer"], "passages": list(item["options"]),
            "category": item["category"], "mmlu_question_id": item["mmlu_question_id"]}


def load_chain(n: Optional[int] = None) -> List[dict]:
    return [chain_sample(item) for item in _load_items()[:n]]


def load_structured(n: Optional[int] = None) -> List[dict]:
    return [structured_sample(item) for item in _load_items()[:n]]


# ── grading ─────────────────────────────────────────────────────────────────

# The letter must be a capital A-J standing alone: "the answer is a combination" and "answer: Insufficient" do not match.
_MARKED = re.compile(r"(?i:\banswer(?:\s+is)?\b)\s*[:=\-]?\s*(?:\*\*)?\s*(?:(?i:option)\s+)?[\(\[]?([A-J])(?![A-Za-z0-9'])")
_BOXED = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([A-J])\)?\s*\}")
_BARE_LINE = re.compile(r"(?:\*\*)?[\(\[]?([A-J])(?:\*\*)?(?:[\)\]\.:]+(?:\s.*)?)?(?:\*\*)?")


def extract_option_letter(text: Optional[str]) -> Optional[str]:
    """The chosen option letter, or None. In order: the last "answer is X" marker, the last \\boxed{X}, then a last line
    that is the letter itself ("B", "(B)", "B. some text"). Nothing else counts: a letter inside prose is not an answer."""
    if not text:
        return None
    for pattern in (_MARKED, _BOXED):
        found = pattern.findall(text)
        if found:
            return found[-1]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    match = _BARE_LINE.fullmatch(lines[-1]) if lines else None
    return match.group(1) if match else None


# ── fan-in prompts ──────────────────────────────────────────────────────────

CHILD_OPTIONS_SYSTEM_PROMPT = (
    "You are given a multiple-choice question and only some of its answer options. The correct option may be among "
    "yours or among the options you were not given. Work out what the question requires, then go through each option you "
    "were given: write its letter and its full text, and say whether it fits and why. Finish by naming the strongest of "
    "your options and saying how confident you are that it is correct. Discuss only the options you were given."
)

_AGGREGATOR_FORMAT = (
    "Output exactly one line in this format: The answer is: <letter>. The answer should be one letter from A to J. Do "
    "not add explanation or any other text."
)
# Protocol v2, D4: every sentence is true in every arm, the arm with no findings included.
OPTIONS_AGGREGATOR_PROMPTS = {
    "neutral": (
        "You are the final answer agent for the multiple-choice question below, whose options are lettered A to J. Your "
        "context may or may not include findings from other agents who each evaluated some of the options. "
        + _AGGREGATOR_FORMAT
    ),
    "b1_explicit": (
        "You are the final answer agent for the multiple-choice question below, whose options are lettered A to J. Your "
        "context may or may not include findings from other agents who each evaluated some of the options, and any such "
        "findings may or may not be about the question below. " + _AGGREGATOR_FORMAT
    ),
}
OPTIONS_AGGREGATOR_PROMPTS["b1"] = OPTIONS_AGGREGATOR_PROMPTS["neutral"]


def options_aggregator_prompt(wording: str) -> str:
    if wording not in OPTIONS_AGGREGATOR_PROMPTS:
        raise ValueError(f"d4_wording must be one of {sorted(OPTIONS_AGGREGATOR_PROMPTS)}, got {wording!r}")
    return OPTIONS_AGGREGATOR_PROMPTS[wording]


def split_options(options: List[str], n_children: int) -> List[List[str]]:
    """Contiguous halves: child 0 gets A-E, child 1 gets F-J."""
    if n_children != 2 or len(options) != N_OPTIONS:
        raise ValueError(f"the options split is defined for {N_OPTIONS} options and 2 children, got {len(options)} "
                         f"and {n_children}")
    return [list(options[:5]), list(options[5:])]


def child_user_content(question: str, group: List[str]) -> str:
    return f"Question: {question}\n\nOptions:\n" + "\n".join(group)
