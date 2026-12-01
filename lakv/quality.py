"""QuALITY (long-article multiple choice), dev split: loader pieces and the scorer.

Source: Hugging Face `emozilla/quality`, split `validation` (QuALITY's own dev set: 2086 questions on 115 articles; the
download is about 14 MB). The test split of QuALITY has no public answers, and its train split is not used.

Article-level splits: every question of one article goes to one split only.
  ids [0, TEST_QUESTIONS)                      test
  ids [TEST_QUESTIONS, +DONOR_QUESTIONS)       donors of the wrong arm (at most DONOR_PER_ARTICLE per article, so the
                                                donor caches come from many articles and cover many lengths)
  ids after that                               dev (tuning), from the remaining articles
The relayed cache of this dataset is mostly the article, so a wrong-arm donor is only usable when its article has about the
same length. That is why donors are spread over many articles. Questions left over from an article that was cut at a split
boundary are dropped, never moved to another split.

The question text handed to the pipelines is "Context:\\n<article>\\n\\nQuestion: <question>\\n\\nOptions:\\nA. ...". The
receivers see only the part from "Question:" on (lakv/pipeline.py, _question_only), so they see the options but not the article.

Pure Python: no torch.
"""

import hashlib
import random
import re
from typing import Dict, List, Optional, Sequence

TEST_QUESTIONS = 300
DONOR_QUESTIONS = 100
DONOR_PER_ARTICLE = 2
SPLIT_SEED = 4321
LETTERS = "ABCD"
HF_NAME = "emozilla/quality"
HF_SPLIT = "validation"


def article_id(article: str) -> str:
    """A stable id for an article (the dataset has none): the first 12 hex digits of the md5 of its text."""
    return hashlib.md5(article.encode("utf-8")).hexdigest()[:12]


def answer_letter(answer) -> str:
    """The gold letter. The dataset's answer is the 0-based index of the right option (0, 1, 2 or 3)."""
    index = int(answer)
    if not 0 <= index < len(LETTERS):
        raise ValueError(f"answer index {index} is not 0 to {len(LETTERS) - 1}")
    return LETTERS[index]


def question_blob(article: str, question: str, options: Sequence[str]) -> str:
    """The text the pipelines get: the article as context, then the question and its lettered options."""
    if len(options) != len(LETTERS):
        raise ValueError(f"expected {len(LETTERS)} options, got {len(options)}")
    lines = [f"{letter}. {option}" for letter, option in zip(LETTERS, options)]
    return f"Context:\n{article}\n\nQuestion: {question}\n\nOptions:\n" + "\n".join(lines)


def rows_to_items(rows: Sequence[dict]) -> List[dict]:
    """One item per dataset row: question blob, gold letter, article id."""
    items = []
    for row in rows:
        items.append({"question": question_blob(row["article"], row["question"], list(row["options"])),
                      "answer": answer_letter(row["answer"]), "article_id": article_id(row["article"])})
    return items


def split_by_article(items: Sequence[dict], seed: int = SPLIT_SEED, n_test: int = TEST_QUESTIONS,
                     n_donors: int = DONOR_QUESTIONS, donors_per_article: int = DONOR_PER_ARTICLE) -> List[dict]:
    """Order the items as test, donors, dev, with no article in two splits. Each returned item has a "split" key.

    Articles are shuffled with `seed`. Test takes whole articles until it has n_test questions; the last test article is cut
    to fit and its other questions are dropped. Donors take up to `donors_per_article` questions of each following article
    until n_donors, and drop the rest of those articles. Dev gets every question of the articles that are left."""
    by_article: Dict[str, List[dict]] = {}
    for item in items:
        by_article.setdefault(item["article_id"], []).append(item)
    article_ids = sorted(by_article)
    random.Random(seed).shuffle(article_ids)

    test, donors, dev = [], [], []
    position = 0
    while len(test) < n_test and position < len(article_ids):
        test.extend(by_article[article_ids[position]][: n_test - len(test)])
        position += 1
    while len(donors) < n_donors and position < len(article_ids):
        donors.extend(by_article[article_ids[position]][: min(donors_per_article, n_donors - len(donors))])
        position += 1
    for article in article_ids[position:]:
        dev.extend(by_article[article])
    if len(test) < n_test or len(donors) < n_donors:
        raise ValueError(f"only {len(test)} test and {len(donors)} donor questions could be made")
    return ([dict(item, split="test") for item in test] + [dict(item, split="donor") for item in donors]
            + [dict(item, split="dev") for item in dev])


def split_report(items: Sequence[dict]) -> Dict[str, Dict[str, int]]:
    """Per split: number of questions and of distinct articles (for the log and the tests)."""
    report: Dict[str, Dict[str, int]] = {}
    for split in ("test", "donor", "dev"):
        chosen = [item for item in items if item["split"] == split]
        report[split] = {"questions": len(chosen), "articles": len({item["article_id"] for item in chosen})}
    return report


def load_quality_items(split: str = HF_SPLIT) -> List[dict]:
    """The article-split items of QuALITY dev, in the order test, donors, dev."""
    from datasets import load_dataset
    rows = load_dataset(HF_NAME)[split]
    return split_by_article(rows_to_items(list(rows)))


# ── scorer ──────────────────────────────────────────────────────────────────

ANSWER_LETTER = re.compile(r"\b[Aa]nswer\s*(?:is|:)?\s*:?\s*\(?([ABCD])\b")
LONE_LETTER = re.compile(r"^\s*\(?([ABCD])\)?[.)]?\s*$")


def extract_choice(text: str) -> Optional[str]:
    """The letter a final answer chose, or None. Reads "The answer is: B" (the last one), or a text that is only a letter.

    A letter in running text is not read: "A" is also an English word, so a guess would score noise."""
    if not text:
        return None
    matches = ANSWER_LETTER.findall(text)
    if matches:
        return matches[-1].upper()
    lone = LONE_LETTER.match(text)
    if lone:
        return lone.group(1)
    return None
