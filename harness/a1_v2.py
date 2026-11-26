"""Model-free helpers for the A1 v2 variant (scripts/a1_cache_equals_text_v2.py, docs/PROTOCOL_V2.md section 4).

A1 v2 asks the same question as A1 (does a relayed cache equal the same tokens as text?) on the stream the D3 fix
produces: every relayed sender turn ends with its stop token, and later prompts carry no second BOS.

The pass criteria are the frozen thresholds of scripts/a1_cache_equals_text.py, minus answer agreement, which is
reported next to the sdpa-vs-eager noise floor and is not gated (PROTOCOL_V2.md section 4).
"""

from typing import Dict, List, Optional, Sequence

from harness.a1_checks import row_mean_kl_max
from lakv.protocol import relayed_turn_ids


def relayed_stream(hop_records: Sequence[dict], upto_hop: int, eos_ids: Sequence[int], stop_id: int) -> List[int]:
    """Token ids the cache handed to agent `upto_hop` stands for under D3.

    Every earlier turn contributes its prompt, its generated tokens and its stop token (one extra stop token if the
    turn hit the token cap). `gen_ids` of a record is what the generation returned, the last sampled token included.
    """
    stream: List[int] = []
    for hop_idx in range(upto_hop):
        record = hop_records[hop_idx]
        stream.extend(relayed_turn_ids(record["prompt_ids"], record["gen_ids"], eos_ids, stop_id))
    return stream


def answer_agreement_report(rows: Sequence[dict]) -> Dict[str, object]:
    """How often the two arms gave the same final answer. Reported, never gated."""
    n = len(rows)
    n_parsed = sum(1 for row in rows if row["same_parsed_answer"])
    n_raw = sum(1 for row in rows if row["same_raw_answer"])
    return {"n_questions": n,
            "n_same_parsed_answer": n_parsed, "parsed_agreement": n_parsed / n if n else None,
            "n_same_raw_answer": n_raw, "raw_agreement": n_raw / n if n else None}


def noise_floor_counts(noise_floor_summary: Optional[dict]) -> Optional[Dict[str, object]]:
    """The text-vs-text (sdpa vs eager) agreement counts from a scripts/a1_noise_floor.py summary.json, or None."""
    if noise_floor_summary is None:
        return None
    return {"parsed": noise_floor_summary.get("parsed_answer_agreement"),
            "raw": noise_floor_summary.get("raw_answer_agreement")}


def gate_verdict_v2(rows: Sequence[dict], min_top1_agreement: float, max_mean_kl: float,
                    model_is_fp32: bool, noise_floor_summary: Optional[dict] = None) -> Dict[str, object]:
    """Pass/fail of the A1 v2 variant from the per-question rows.

    Gated (all four must hold): zero continuity problems; zero cache-length mismatches; every question's largest
    per-hop mean KL at most `max_mean_kl`; every question's decisive top-1 agreement at least `min_top1_agreement`.
    Answer agreement is only reported. On an fp32 model a value below 1.0 adds a warning (it was 1.0 in the v1
    fp32 runs); the warning does not fail the gate.
    """
    n = len(rows)
    if n == 0:
        return {"passed": False, "reason": "no rows"}

    n_continuity = sum(row["n_continuity_problems"] for row in rows)
    n_length = sum(row["n_length_problems"] for row in rows)
    n_low_top1 = sum(1 for row in rows if row["top1_agree_min"] < min_top1_agreement)
    n_high_kl = sum(1 for row in rows if row_mean_kl_max(row) > max_mean_kl)

    failures: List[str] = []
    if n_continuity > 0:
        failures.append(f"{n_continuity} position/mask continuity problems")
    if n_length > 0:
        failures.append(f"{n_length} cache-length mismatches")
    if n_high_kl > 0:
        failures.append(f"{n_high_kl} questions with mean KL > {max_mean_kl}")
    if n_low_top1 > 0:
        failures.append(f"{n_low_top1} questions with decisive top-1 agreement < {min_top1_agreement}")

    agreement = answer_agreement_report(rows)
    warnings: List[str] = []
    if model_is_fp32 and agreement["n_same_parsed_answer"] < n:
        warnings.append(f"fp32 model but parsed answer agreement is {agreement['parsed_agreement']:.3f} (< 1.0); "
                        f"not a failure, look at the disagreeing questions")

    return {"passed": len(failures) == 0, "failures": failures, "warnings": warnings,
            "n_questions": n, "n_continuity_problems": n_continuity, "n_length_problems": n_length,
            "n_questions_high_kl": n_high_kl, "n_questions_low_top1": n_low_top1,
            "answer_agreement_gated": False, "answer_agreement": agreement,
            "noise_floor_text_vs_text": noise_floor_counts(noise_floor_summary)}
