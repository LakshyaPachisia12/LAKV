"""harness/clusters.py: article clusters for QuALITY rows."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness import clusters as clusters_module  # noqa: E402
from harness.clusters import clusters_for, clusters_from_rows, is_clustered, quality_clusters  # noqa: E402


def test_only_longctx_is_clustered():
    assert is_clustered("longctx")
    assert not is_clustered("hotpotqa")
    assert not is_clustered("2wiki")
    assert not is_clustered("gsm8k")


def test_clusters_from_rows_skips_rows_without_article():
    rows = [{"qid": 0, "article_id": "a"}, {"qid": 1}, {"qid": 2, "article_id": None}, {"qid": 3, "article_id": "b"}]
    assert clusters_from_rows(rows) == {0: "a", 3: "b"}


def test_quality_clusters_uses_item_order():
    items = [{"article_id": "x"}, {"article_id": "x"}, {"article_id": "y"}]
    assert quality_clusters(items) == {0: "x", 1: "x", 2: "y"}


def test_clusters_for_other_datasets_is_none():
    assert clusters_for("hotpotqa", [{"qid": 0}]) is None


def test_clusters_for_uses_rows_before_the_dataset(monkeypatch):
    monkeypatch.setattr(clusters_module, "quality_clusters", lambda items=None: {0: "from_dataset", 1: "from_dataset"})
    rows = [{"qid": 0, "article_id": "from_row"}, {"qid": 1}]
    assert clusters_for("longctx", rows) == {0: "from_row", 1: "from_dataset"}


def test_clusters_for_does_not_load_dataset_when_rows_have_articles(monkeypatch):
    def fail(items=None):
        raise AssertionError("dataset should not be loaded")
    monkeypatch.setattr(clusters_module, "quality_clusters", fail)
    rows = [{"qid": 0, "article_id": "a"}]
    assert clusters_for("longctx", rows) == {0: "a"}
