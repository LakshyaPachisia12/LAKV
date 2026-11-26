"""Read-only helpers for logs/A1_FOLLOWUP2.md (tested in tests/test_followup2.py).

Everything here works on already-saved rows (the A1 gate run and the margin run) and on
source text. Nothing loads a model.
"""

from typing import Dict, List, Optional, Sequence

TOKEN_ID_KEYS = ("input_ids", "token_ids", "gen_ids", "prompt_ids", "stream", "ids")
LONG_INT_LIST = 20


def find_line(source: str, needle: str) -> Optional[int]:
    """1-based line number of the first line containing `needle`, or None."""
    for number, line in enumerate(source.splitlines(), start=1):
        if needle in line:
            return number
    return None


def _walk(value, path: str, found: List[str]) -> None:
    if isinstance(value, dict):
        for key, inner in value.items():
            inner_path = f"{path}.{key}" if path else str(key)
            if key in TOKEN_ID_KEYS and isinstance(inner, list):
                found.append(inner_path)
            _walk(inner, inner_path, found)
    elif isinstance(value, list):
        is_long_ints = len(value) >= LONG_INT_LIST and all(isinstance(v, int) for v in value)
        if is_long_ints:
            found.append(path)
        for position, inner in enumerate(value[:3]):
            _walk(inner, f"{path}[{position}]", found)


def token_id_fields(row: dict) -> List[str]:
    """Paths in one row that look like stored token ids (by key name, or a long list of ints)."""
    found: List[str] = []
    _walk(row, "", found)
    return found


def stored_field_names(row: dict) -> List[str]:
    """Top-level keys of a row, sorted."""
    return sorted(row.keys())


def index_offsets(gate_rows: Sequence[dict], margin_rows: Sequence[dict]) -> List[Dict[str, object]]:
    """Per margin-run question: the gate run's first-divergence index vs the margin run's recorded one.

    The gate stores `intermediate_first_divergence` (one entry per intermediate hop: index of the
    first differing GENERATED token id, None if identical). The margin run stores the hop and index of
    the first difference between its RECORDED top-1 ids. offset = recorded - gate when both are in the
    same hop, else None.
    """
    gate_by_idx = {row["idx"]: row for row in gate_rows}
    out = []
    for margin in margin_rows:
        gate = gate_by_idx.get(margin["idx"])
        gate_div = gate["intermediate_first_divergence"] if gate else None
        hop = margin.get("hop")
        gate_index = None
        if gate_div is not None and hop is not None and hop < len(gate_div):
            gate_index = gate_div[hop]
        offset = None
        if gate_index is not None and margin.get("index") is not None:
            offset = margin["index"] - gate_index
        out.append({"idx": margin["idx"], "gate_divergence": gate_div, "margin_hop": hop,
                    "margin_index": margin.get("index"), "gate_index_same_hop": gate_index,
                    "offset": offset})
    return out


def mismatch_summary(margin_rows: Sequence[dict]) -> Dict[str, object]:
    """Distribution of chosen_vs_generated_mismatches over the margin rows."""
    values = [row["chosen_vs_generated_mismatches"] for row in margin_rows]
    return {"values": values, "n_rows": len(values), "total": sum(values),
            "n_rows_with_any": sum(1 for v in values if v > 0)}


def near_tie_fractions(margin_rows: Sequence[dict], exclude_idx: Optional[int],
                       threshold: float = 0.5) -> Dict[str, object]:
    """Share of diverging questions whose text-arm recorded gap is below `threshold`.

    Rows with no divergence are ignored. If exclude_idx is given that question is left out.
    A diverging row with no text gap counts as not near-tie.
    """
    considered = [r for r in margin_rows if r.get("hop") is not None and r["idx"] != exclude_idx]
    n_near = 0
    for row in considered:
        gap = row.get("text_margin")
        if gap is not None and gap < threshold:
            n_near += 1
    fraction = n_near / len(considered) if considered else None
    return {"n": len(considered), "n_near_tie": n_near, "fraction": fraction}


def max_kv_relative_error(gate_rows: Sequence[dict]) -> Optional[float]:
    """Largest K/V relative error over all receiver-hop comparisons."""
    values = []
    for row in gate_rows:
        for comp in row["hop_comparisons"]:
            if "kv" in comp:
                values.append(comp["kv"]["relative_error"])
    return max(values) if values else None


def length_agreement(gate_rows: Sequence[dict]) -> Dict[str, int]:
    """How many receiver hops have relayed-cache length == token-stream length."""
    n_total = 0
    n_ok = 0
    for row in gate_rows:
        for comp in row["hop_comparisons"]:
            n_total += 1
            if comp["length_ok"] and comp["stream_len"] == comp["injected_len"]:
                n_ok += 1
    return {"n_hops": n_total, "n_length_ok": n_ok}


def hop_identity_counts(gate_rows: Sequence[dict]) -> Dict[str, int]:
    """Per intermediate hop, how many questions have identical generated ids in the two arms."""
    counts: Dict[str, int] = {}
    for row in gate_rows:
        for hop, first in enumerate(row["intermediate_first_divergence"]):
            key = f"hop{hop}_identical"
            counts[key] = counts.get(key, 0) + (1 if first is None else 0)
    counts["n_questions"] = len(gate_rows)
    return counts


def first_token_difference(ids_a: Sequence[int], ids_b: Sequence[int]) -> Optional[int]:
    """Index of the first differing id; if one is a prefix of the other, the shorter length."""
    for position, (a, b) in enumerate(zip(ids_a, ids_b)):
        if a != b:
            return position
    if len(ids_a) != len(ids_b):
        return min(len(ids_a), len(ids_b))
    return None
