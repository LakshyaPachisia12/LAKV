"""Compare two saved runs of the same config question by question (tests/test_run_compare.py)."""

from typing import Dict, List, Sequence


def by_idx(per_sample: Sequence[dict], max_idx: int) -> Dict[int, dict]:
    """Rows with idx < max_idx, keyed by idx."""
    rows = {}
    for row in per_sample:
        if row["idx"] < max_idx:
            rows[row["idx"]] = row
    return rows


def compare_runs(old_rows: Dict[int, dict], new_rows: Dict[int, dict]) -> Dict[str, object]:
    """How many questions agree on question text, every hop's output, final answer and label."""
    shared = sorted(set(old_rows) & set(new_rows))
    result = {
        "n_old": len(old_rows), "n_new": len(new_rows), "n_shared": len(shared),
        "same_question": 0, "same_all_hop_texts": 0, "same_raw_answer": 0,
        "label_differs": 0, "old_correct": 0, "new_correct": 0,
        "differing_raw_idx": [],
    }
    for idx in shared:
        old = old_rows[idx]
        new = new_rows[idx]
        if old.get("question") == new.get("question"):
            result["same_question"] += 1
        if old.get("hop_texts") == new.get("hop_texts"):
            result["same_all_hop_texts"] += 1
        if old.get("raw_answer") == new.get("raw_answer"):
            result["same_raw_answer"] += 1
        else:
            result["differing_raw_idx"].append(idx)
        old_ok = bool(old.get("correct"))
        new_ok = bool(new.get("correct"))
        if old_ok != new_ok:
            result["label_differs"] += 1
        result["old_correct"] += int(old_ok)
        result["new_correct"] += int(new_ok)
    return result


def extract_block(source: str, start: str, end: str) -> str:
    """Text from the first `start` up to the next `end` after it ('' if start is absent)."""
    i = source.find(start)
    if i < 0:
        return ""
    j = source.find(end, i + len(start))
    if j < 0:
        return source[i:]
    return source[i:j]


def same_blocks(source_a: str, source_b: str, blocks: Dict[str, tuple]) -> List[dict]:
    """For each named (start, end) block: found in both sources, and identical."""
    out = []
    for name, (start, end) in blocks.items():
        a = extract_block(source_a, start, end)
        b = extract_block(source_b, start, end)
        out.append({"block": name, "found": bool(a) and bool(b), "identical": bool(a) and a == b})
    return out
