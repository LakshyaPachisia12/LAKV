"""Read-only analysis helpers for an A1 run's rows.jsonl (tested in tests/test_a1_followup.py)."""

from typing import Dict, List, Sequence

# Fields an A1 row would need for per-step / per-position analysis. None of the
# rows written by scripts/a1_cache_equals_text.py up to commit 7dea64a has them.
PER_POSITION_FIELDS = ("step_margins", "per_position_logits", "position_diffs", "scores")


def differing_questions(rows: Sequence[dict], flag: str) -> List[int]:
    """Indices of rows where rows[flag] (e.g. 'same_parsed_answer') is False."""
    out = []
    for row in rows:
        if not row[flag]:
            out.append(row["idx"])
    return out


def has_per_position_data(rows: Sequence[dict]) -> bool:
    """True if any row (or any hop comparison) stores per-position / per-step values."""
    for row in rows:
        for name in PER_POSITION_FIELDS:
            if name in row:
                return True
        for comp in row.get("hop_comparisons", []):
            for name in PER_POSITION_FIELDS:
                if name in comp or name in comp.get("logits", {}):
                    return True
    return False


def largest_hop_diffs(rows: Sequence[dict], k: int) -> List[Dict[str, object]]:
    """The k (question, hop) pairs with the largest stored max |logit difference|."""
    items = []
    for row in rows:
        for comp in row["hop_comparisons"]:
            if "logits" not in comp:
                continue
            logits = comp["logits"]
            items.append({
                "idx": row["idx"], "hop": comp["hop"],
                "max_abs_diff": logits["max_abs_diff"],
                "n_positions": logits["n_positions"],
                "top1_agree": logits["top1_agree"],
                "top1_agree_decisive": logits["top1_agree_decisive"],
                "mean_kl": logits["mean_kl"],
                "answer_differs": not row["same_parsed_answer"],
            })
    items.sort(key=lambda item: item["max_abs_diff"], reverse=True)
    return items[:k]


def divergence_rows(rows: Sequence[dict], indices: Sequence[int]) -> List[Dict[str, object]]:
    """For the given questions: both arms' answers, scores, and where intermediate hops diverged."""
    wanted = set(indices)
    out = []
    for row in rows:
        if row["idx"] not in wanted:
            continue
        out.append({
            "idx": row["idx"],
            "cache_answer": row["cache_arm"]["answer"],
            "text_answer": row["text_arm"]["answer"],
            "cache_correct": row["cache_arm"]["correct"],
            "text_correct": row["text_arm"]["correct"],
            "intermediate_first_divergence": row["intermediate_first_divergence"],
            "same_parsed_answer": row["same_parsed_answer"],
        })
    return out
