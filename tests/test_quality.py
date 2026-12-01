"""lakv/quality.py: question text, article-level splits and the multiple-choice scorer. CPU, no model.

The last block uses the real QuALITY dev data if it is in the local Hugging Face cache (skipped otherwise; nothing is
downloaded)."""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "search"))

from hp_common import POOL_SIZE  # noqa: E402
from lakv import quality  # noqa: E402
from lakv.evaluator import score_sample  # noqa: E402
from lakv.pipeline import LAKVPipeline  # noqa: E402

OPTIONS = ["seven years", "ten hours", "twelve years", "one hour"]


def synthetic_items(sizes):
    """Items for articles with the given numbers of questions."""
    rows = []
    for article_number, size in enumerate(sizes):
        for question_number in range(size):
            rows.append({"article": f"article text {article_number}", "question": f"q{article_number}.{question_number}",
                         "options": OPTIONS, "answer": question_number % 4})
    return quality.rows_to_items(rows)


# ── question text ───────────────────────────────────────────────────────────


def test_article_id_is_stable_short_and_different_for_different_articles():
    assert quality.article_id("some article") == quality.article_id("some article")
    assert quality.article_id("some article") != quality.article_id("another article")
    assert len(quality.article_id("some article")) == 12


@pytest.mark.parametrize("index, letter", [(0, "A"), (1, "B"), (2, "C"), (3, "D"), ("2", "C")])
def test_answer_letter_is_the_zero_based_option(index, letter):
    assert quality.answer_letter(index) == letter


@pytest.mark.parametrize("bad", [4, -1])
def test_answer_letter_refuses_an_index_outside_the_options(bad):
    with pytest.raises(ValueError):
        quality.answer_letter(bad)


def test_question_blob_puts_the_article_first_then_the_question_and_lettered_options():
    blob = quality.question_blob("THE ARTICLE", "What happened?", OPTIONS)
    assert blob == ("Context:\nTHE ARTICLE\n\nQuestion: What happened?\n\nOptions:\n"
                    "A. seven years\nB. ten hours\nC. twelve years\nD. one hour")
    with pytest.raises(ValueError, match="4 options"):
        quality.question_blob("a", "q", OPTIONS[:3])


def test_a_receiver_that_does_not_see_the_article_still_sees_the_question_and_options():
    blob = quality.question_blob("THE ARTICLE", "What happened?", OPTIONS)
    receiver_view = LAKVPipeline._question_only(blob)
    assert "THE ARTICLE" not in receiver_view
    assert receiver_view.startswith("Question: What happened?") and "D. one hour" in receiver_view


def test_rows_to_items_carries_the_gold_letter_and_the_article_id():
    item = quality.rows_to_items([{"article": "A1", "question": "q", "options": OPTIONS, "answer": 3}])[0]
    assert item["answer"] == "D" and item["article_id"] == quality.article_id("A1") and "Options:" in item["question"]


# ── article-level splits ────────────────────────────────────────────────────

SIZES = [12, 5, 9, 14, 7, 16, 3, 11, 8, 10, 13, 6, 15, 4, 9, 12, 7, 11, 5, 10, 8, 14, 6, 9, 13]
SMALL = dict(n_test=30, n_donors=10, donors_per_article=2)


def small_split(seed=quality.SPLIT_SEED, sizes=SIZES):
    return quality.split_by_article(synthetic_items(sizes), seed=seed, **SMALL)


def articles(items, split):
    return {item["article_id"] for item in items if item["split"] == split}


def test_split_by_article_gives_exactly_the_requested_test_and_donor_questions_in_order():
    items = small_split()
    splits = [item["split"] for item in items]
    assert splits.count("test") == 30 and splits.count("donor") == 10
    assert splits == sorted(splits, key=["test", "donor", "dev"].index)


def test_split_by_article_never_puts_one_article_in_two_splits():
    items = small_split()
    test, donor, dev = articles(items, "test"), articles(items, "donor"), articles(items, "dev")
    assert not (test & donor) and not (test & dev) and not (donor & dev)


def test_split_by_article_takes_at_most_the_donor_limit_from_each_donor_article():
    items = small_split()
    per_article = {}
    for item in items:
        if item["split"] == "donor":
            per_article[item["article_id"]] = per_article.get(item["article_id"], 0) + 1
    assert max(per_article.values()) == 2 and len(per_article) == 5


def test_split_by_article_drops_the_leftover_questions_of_a_cut_article_instead_of_moving_them():
    everything = synthetic_items(SIZES)
    items = small_split()
    kept = {item["question"] for item in items}
    dropped = [item for item in everything if item["question"] not in kept]
    assert dropped, "the sizes were chosen so that articles are cut at the boundaries"
    used_articles = articles(items, "test") | articles(items, "donor")
    assert all(item["article_id"] in used_articles for item in dropped)
    assert not any(item["question"] in kept for item in dropped)


def test_split_by_article_gives_dev_every_question_of_its_articles():
    items = small_split()
    dev_articles = articles(items, "dev")
    expected = sum(size for number, size in enumerate(SIZES)
                   if quality.article_id(f"article text {number}") in dev_articles)
    assert sum(1 for item in items if item["split"] == "dev") == expected


def test_split_by_article_is_deterministic_and_the_seed_changes_it():
    assert small_split() == small_split()
    assert [i["question"] for i in small_split(seed=1)] != [i["question"] for i in small_split(seed=2)]


def test_split_by_article_refuses_a_dataset_that_is_too_small():
    with pytest.raises(ValueError, match="could be made"):
        quality.split_by_article(synthetic_items([5, 5]), **SMALL)


def test_split_report_counts_questions_and_articles_per_split():
    report = quality.split_report(small_split())
    assert report["test"]["questions"] == 30 and report["donor"] == {"questions": 10, "articles": 5}
    assert report["dev"]["articles"] >= 1


# ── scorer ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("text, expected", [
    ("The answer is: B", "B"), ("the answer is C", "C"), ("Answer: D", "D"), ("The answer is: (A)", "A"),
    ("Reasoning... The answer is: A\nBut the answer is: C", "C"),     # the last stated answer
    ("B", "B"), (" (c) ", None), ("(C).", "C"), ("B.", "B"),
    ("The answer is a thing", None),                                    # a lowercase word is not a letter
    ("I think it is probably B or C", None), ("", None), (None, None),
])
def test_extract_choice(text, expected):
    assert quality.extract_choice(text) == expected


def test_score_sample_scores_a_letter_against_the_gold_letter():
    assert score_sample("quality", "The answer is: C", "C") == ("C", True, 1.0)
    assert score_sample("quality", "The answer is: B", "C") == ("B", False, 0.0)
    assert score_sample("quality", "no idea", "C") == (None, False, 0.0)


# ── the real data, when cached ──────────────────────────────────────────────


@pytest.fixture(scope="module")
def real_items():
    pytest.importorskip("datasets")
    try:
        return quality.load_quality_items()
    except Exception:
        pytest.skip("QuALITY dev is not in the local Hugging Face cache")


def test_real_quality_pool_size_matches_the_value_in_hp_common(real_items):
    assert len(real_items) == POOL_SIZE["longctx"]


def test_real_quality_splits_are_the_documented_size_and_share_no_article(real_items):
    report = quality.split_report(real_items)
    assert report["test"]["questions"] == quality.TEST_QUESTIONS and report["donor"]["questions"] == quality.DONOR_QUESTIONS
    assert report["dev"]["questions"] >= 100
    test, donor, dev = (articles(real_items, name) for name in ("test", "donor", "dev"))
    assert not (test & donor) and not (test & dev) and not (donor & dev)
    assert set(item["answer"] for item in real_items) == set("ABCD")
