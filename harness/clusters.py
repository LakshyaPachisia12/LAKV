"""Which cluster each question belongs to, for cluster bootstrap CIs.

Only the long-context dataset (QuALITY) is clustered: its questions share articles, so they are not independent.
A cluster is an article id. Other datasets have one question per context, so they have no clusters here.
"""

from typing import Dict, List, Optional

CLUSTERED_DATASETS = ("longctx",)


def is_clustered(dataset: str) -> bool:
    return dataset in CLUSTERED_DATASETS


def clusters_from_rows(rows: List[dict]) -> Dict[int, str]:
    """{qid: article_id} from the rows that logged an article id."""
    clusters = {}
    for row in rows:
        article = row.get("article_id")
        if article is not None:
            clusters[row["qid"]] = article
    return clusters


def quality_clusters(items: Optional[List[dict]] = None) -> Dict[int, str]:
    """{qid: article_id} for the QuALITY test split, read from the dataset itself.

    Question id i is item i of lakv.quality.load_quality_items(), so this needs the dataset (cached download), not
    the model. Used for result rows written before article_id was saved in them.
    """
    if items is None:
        from lakv.quality import load_quality_items
        items = load_quality_items()
    return {qid: item["article_id"] for qid, item in enumerate(items)}


def clusters_for(dataset: str, rows: List[dict]) -> Optional[Dict[int, str]]:
    """Clusters for a cell's rows, or None if the dataset is not clustered.

    Rows that carry article_id are used first. Rows that do not (older results) fall back to the dataset."""
    if not is_clustered(dataset):
        return None
    clusters = clusters_from_rows(rows)
    missing = [row["qid"] for row in rows if row["qid"] not in clusters]
    if missing:
        fallback = quality_clusters()
        for qid in missing:
            if qid in fallback:
                clusters[qid] = fallback[qid]
    return clusters
