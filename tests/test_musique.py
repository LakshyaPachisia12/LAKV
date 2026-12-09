"""MuSiQue loader, alias scoring and dataset wiring (CPU only, no download: fake records)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "search"))

import run  # noqa: E402
from harness.condition_plan import DATASET_NAMES, make_plan  # noqa: E402
from harness.condition_runner import SPLITS  # noqa: E402
from hp_common import POOL_SIZE, get_question_ids  # noqa: E402
from lakv.evaluator import score_sample  # noqa: E402
from lakv.pipeline import PROMPT_SETS, neutral_prompt_set  # noqa: E402


def record(i, hops=2, answerable=True, aliases=None):
    paragraphs = [{"idx": k, "title": f"T{i}_{k}", "paragraph_text": f"text {i} {k}", "is_supporting": k in (1, 3)}
                  for k in (3, 0, 2, 1)]   # out of order on purpose
    return {"id": f"{hops}hop__{i}_{i + 1}", "paragraphs": paragraphs, "question": f"Q{i}?", "answer": f"A{i}",
            "answer_aliases": aliases or [], "answerable": answerable}


def test_items_format_like_hotpotqa_and_keep_aliases_and_hops():
    items = run.musique_items([record(0, 3, aliases=["Alt"])], with_gold_titles=True)
    item = items[0]
    assert item["question"].startswith("Context:\n[T0_0] text 0 0\n\n[T0_1] text 0 1")   # sorted by idx
    assert item["question"].endswith("\n\nQuestion: Q0?")
    assert item["answer"] == "A0" and item["answer_aliases"] == ["Alt"] and item["hops"] == 3
    assert item["gold_titles"] == ["T0_1", "T0_3"]


def test_items_drop_unanswerable_and_shuffle_reproducibly():
    records = [record(i, hops=2 if i < 50 else 4) for i in range(100)] + [record(999, answerable=False)]
    a = run.musique_items(records)
    b = run.musique_items(records)
    assert [x["musique_id"] for x in a] == [x["musique_id"] for x in b]   # fixed seed
    assert len(a) == 100 and all(x["musique_id"] != "2hop__999_1000" for x in a)
    assert {x["hops"] for x in a[:30]} == {2, 4}   # the shuffle mixes hop counts into the first items
    assert [x["musique_id"] for x in a] != [x["musique_id"] for x in run.musique_items(records, seed=1)]
    assert "gold_titles" not in a[0]


def test_alias_scoring():
    assert score_sample("musique", "Answer: Alt", "A0", aliases=["Alt"])[1] is True
    assert score_sample("musique", "Answer: A0", "A0", aliases=["Alt"])[1] is True
    pred, ok, f1 = score_sample("musique", "Answer: nothing", "A0", aliases=["Alt"])
    assert ok is False and f1 == 0.0
    # partial match: F1 is the best over golds
    assert score_sample("musique", "Answer: New York", "York City", aliases=["New York City"])[2] > \
        score_sample("musique", "Answer: New York", "York City")[2]
    # no aliases: unchanged behaviour on other datasets
    assert score_sample("hotpotqa", "Answer: Paris", "Paris") == ("Paris", True, 1.0)


def test_wiring():
    assert DATASET_NAMES["musique"] == "musique" and SPLITS["musique"] == "validation"
    assert POOL_SIZE["musique"] == 2417 and get_question_ids("musique", "test") == list(range(300))
    assert len(get_question_ids("musique", "dev")) == 100
    for suffix in ("", "_neutral", "_neutral_b1", "_neutral_b1_explicit"):
        assert PROMPT_SETS["musique" + suffix] is PROMPT_SETS["hotpotqa" + suffix]
    assert neutral_prompt_set("musique", "b1") == neutral_prompt_set("hotpotqa", "b1")
    plan = make_plan({"model": "m", "dataset": "musique", "layout": "chain", "relay": "cache", "arm": "real",
                      "prompt_template": "v2_neutral_b", "max_new_tokens": 128})
    assert plan.dataset == "musique"


def test_dispatch_calls_the_musique_loader(monkeypatch):
    seen = {}
    monkeypatch.setattr(run, "load_musique", lambda split, n, with_gold_titles=False:
                        seen.update(split=split, n=n, gold=with_gold_titles) or ["x"])
    assert run.load_dataset_samples("musique", "validation", 5, with_gold_titles=True) == ["x"]
    assert seen == {"split": "validation", "n": 5, "gold": True}
