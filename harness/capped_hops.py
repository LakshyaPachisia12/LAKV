"""Count the generated turns of a finished chain run that hit the token cap (scripts/count_capped_hops.py). Read-only.

What the saved files allow. experiment_results.json keeps, per question, the decoded text of every intermediate turn
(`hop_texts`) and of the final turn (`raw_answer`). It keeps no token counts and no "hit the cap" flag. A run made with
--fix_d3 also keeps `d3`, an exact capped flag for each INTERMEDIATE turn (never for the final turn). So a turn is counted as
capped here by re-tokenizing its saved text and comparing with the cap (512): an inference, not a record. It can be off by a
few tokens (decoding and re-encoding is not always the identity), so turns within `margin` tokens below the cap are
reported separately as "near the cap". A turn that stopped by itself is shorter than the cap, except in the rare case that it
stopped at exactly the cap.
"""

from typing import Callable, Dict, List, Optional, Sequence

HOP_NAMES = {0: "hop 0 (Reasoner)", 1: "hop 1 (Verifier)", 2: "hop 2 (Finalizer)"}


def turn_texts(sample: dict) -> List[Optional[str]]:
    """The saved decoded texts of one question's turns, in order: the intermediate turns, then the final answer."""
    texts: List[Optional[str]] = list(sample.get("hop_texts") or [])
    texts.append(sample.get("raw_answer"))
    return texts


def has_turn_texts(cell: dict) -> bool:
    """True when the cell saved the decoded text of its turns (chain and text-relay cells do; RLM cells do not)."""
    scored = [sample for sample in cell.get("per_sample", []) if not sample.get("skipped")]
    return len(scored) > 0 and all("hop_texts" in sample and "raw_answer" in sample for sample in scored)


def new_counts() -> Dict[str, object]:
    return {"n_questions": 0, "n_turns": 0, "n_capped": 0, "n_near_cap": 0, "n_questions_with_capped": 0,
            "capped_by_hop": {}, "longest_turn_tokens": 0, "exact_flags_intermediate": 0, "exact_flags_capped": 0,
            "exact_flags_agree": 0}


def count_cell(cell: dict, count_tokens: Callable[[str], int], cap: int = 512, margin: int = 8) -> Dict[str, object]:
    """Per-arm counts. Skipped questions and turns without text (an out-of-memory question) are left out."""
    counts = new_counts()
    for sample in cell["per_sample"]:
        if sample.get("skipped") or sample.get("oom_skipped"):
            continue
        counts["n_questions"] += 1
        any_capped = False
        exact = {entry["agent_idx"]: bool(entry["capped"]) for entry in sample.get("d3", [])}
        for hop, text in enumerate(turn_texts(sample)):
            if text is None:
                continue
            length = count_tokens(text)
            counts["n_turns"] += 1
            counts["longest_turn_tokens"] = max(counts["longest_turn_tokens"], length)
            inferred_capped = length >= cap
            if inferred_capped:
                counts["n_capped"] += 1
                any_capped = True
                key = HOP_NAMES.get(hop, f"hop {hop}")
                counts["capped_by_hop"][key] = counts["capped_by_hop"].get(key, 0) + 1
            elif length >= cap - margin:
                counts["n_near_cap"] += 1
            if hop in exact:
                counts["exact_flags_intermediate"] += 1
                counts["exact_flags_capped"] += int(exact[hop])
                counts["exact_flags_agree"] += int(exact[hop] == inferred_capped)
        if any_capped:
            counts["n_questions_with_capped"] += 1
    return counts


def count_run(results: Dict[str, dict], count_tokens: Callable[[str], int], cap: int = 512, margin: int = 8,
              configs: Optional[Sequence[str]] = None) -> Dict[str, dict]:
    """count_cell for every config of a run that saved its turn texts (or the named `configs`), keyed by config name."""
    report: Dict[str, dict] = {}
    for name, cell in results.items():
        if name.startswith("_") or "per_sample" not in cell:
            continue
        if configs is not None and name not in configs:
            continue
        if not has_turn_texts(cell):
            report[name] = {"cannot_count": "this cell did not save the decoded text of its turns"}
            continue
        report[name] = count_cell(cell, count_tokens, cap, margin)
    return report


def method_text(cap: int, margin: int, tokenizer_name: str, any_exact_flags: bool) -> List[str]:
    """Plain statement of how a turn is known to be capped, for the printout."""
    lines = [
        f"HOW A CAPPED TURN IS DETECTED: the saved results hold the decoded text of every turn, not its token count and not a",
        f"'hit the cap' flag. A turn is counted as capped when its saved text, re-tokenized with the {tokenizer_name} tokenizer,",
        f"has at least {cap} tokens (the generation cap). This is an inference. Re-encoding can differ from the generated ids by a",
        f"few tokens, so turns with {cap - margin} to {cap - 1} tokens are reported as 'near the cap' and not counted; a turn that",
        f"stopped by itself at exactly {cap} tokens would be counted wrongly (rare).",
    ]
    if any_exact_flags:
        lines.append("Cells of a --fix_d3 run also hold an exact capped flag for each intermediate turn; the report compares it "
                     "with the inference (final turns have no such flag).")
    else:
        lines.append("No cell here has exact capped flags (they exist only for runs made with --fix_d3), so nothing checks the inference.")
    return lines


def format_report(report: Dict[str, dict], cap: int, margin: int, tokenizer_name: str) -> str:
    any_exact = any(entry.get("exact_flags_intermediate", 0) > 0 for entry in report.values())
    lines = list(method_text(cap, margin, tokenizer_name, any_exact))
    lines.append("")
    for name, entry in report.items():
        if "cannot_count" in entry:
            lines.append(f"{name}: CANNOT COUNT, {entry['cannot_count']}")
            continue
        lines.append(f"{name}: {entry['n_questions']} questions, {entry['n_turns']} turns; capped turns {entry['n_capped']} "
                     f"({entry['n_capped'] / max(entry['n_turns'], 1):.1%}); questions with at least one capped turn "
                     f"{entry['n_questions_with_capped']}; near the cap (not counted) {entry['n_near_cap']}; longest turn "
                     f"{entry['longest_turn_tokens']} tokens")
        if entry["capped_by_hop"]:
            lines.append("    capped by hop: " + ", ".join(f"{hop} {count}" for hop, count in entry["capped_by_hop"].items()))
        if entry["exact_flags_intermediate"]:
            lines.append(f"    exact flags (intermediate turns only): {entry['exact_flags_capped']} capped of "
                         f"{entry['exact_flags_intermediate']}; the inference agrees on {entry['exact_flags_agree']}")
    return "\n".join(lines)
