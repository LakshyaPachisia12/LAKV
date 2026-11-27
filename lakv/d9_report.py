"""D9 reporting (docs/PROTOCOL_V2.md, --report_d9): what the length-matched (wrong) arm lost, per cell.

The length-matched arm skips a question when no donor cache is within +/-5% of the real cache length. The decision
(D9) keeps the tolerance and asks for the skips to be reported, the analysis to use the matched subset (the questions
every arm scored), and real vs none to be reported on the full set as well. This module builds that report from a
finished run's per-sample records. It adds output only; nothing it reads or writes changes a result.

For a wrong-arm config `<base>_audit_length_matched`, the real arm is `<base>` and the none arm is
`<base>_audit_dropped` (for example A_nopass, A_nopass_audit_dropped).
"""

from typing import Dict, List, Optional

from lakv.causal_audit import LENGTH_MATCH_TOLERANCE
from lakv.skipped import skip_entry
from lakv.stats import mcnemar_test

WRONG_SUFFIX = "_audit_length_matched"
NONE_SUFFIX = "_audit_dropped"


def wrong_arm_configs(all_results: Dict[str, dict]) -> List[str]:
    """The length-matched configs in a run's results."""
    return [name for name in all_results if name.endswith(WRONG_SUFFIX) and "per_sample" in all_results[name]]


def matched_indices(wrong_samples: List[dict]) -> List[int]:
    """Question indices the wrong arm scored (not skipped, not out of memory)."""
    return [s["idx"] for s in wrong_samples if skip_entry(s) is None]


def length_ratio_check(wrong_samples: List[dict], tolerance: float = LENGTH_MATCH_TOLERANCE) -> Dict[str, object]:
    """How close the donor cache length is to the real one: every logged hop's donor/target ratio vs 1 +/- tolerance."""
    ratios: List[float] = []
    for sample in wrong_samples:
        for log in sample.get("audit_logs") or []:
            if log.get("len_ratio") is not None:
                ratios.append(float(log["len_ratio"]))
    outside = [r for r in ratios if abs(r - 1.0) > tolerance + 1e-9]
    return {"tolerance": tolerance, "n_hops": len(ratios), "n_outside_tolerance": len(outside),
            "min_ratio": min(ratios) if ratios else None, "max_ratio": max(ratios) if ratios else None}


def restrict_to(samples: List[dict], indices: Optional[List[int]]) -> List[dict]:
    """The samples whose idx is in `indices` (all of them when `indices` is None)."""
    if indices is None:
        return list(samples)
    wanted = set(indices)
    return [s for s in samples if s["idx"] in wanted]


def paired_summary(samples_a: List[dict], samples_b: List[dict]) -> Optional[Dict[str, object]]:
    """Accuracy of each arm on the questions both scored, the discordant counts and the exact McNemar p."""
    try:
        test = mcnemar_test(samples_a, samples_b)
    except ValueError:
        return None
    n_paired = test.n_both_correct + test.n_both_wrong + test.n_a_only + test.n_b_only
    return {"n_paired": n_paired,
            "accuracy_a": (test.n_both_correct + test.n_a_only) / n_paired,
            "accuracy_b": (test.n_both_correct + test.n_b_only) / n_paired,
            "a_only_correct": test.n_a_only, "b_only_correct": test.n_b_only, "mcnemar_exact_p": test.p_value}


def cell_report(all_results: Dict[str, dict], wrong_config: str, n_expected: int) -> Dict[str, object]:
    """The D9 report of one wrong-arm cell."""
    base = wrong_config[: -len(WRONG_SUFFIX)]
    none_config = base + NONE_SUFFIX
    wrong_samples = all_results[wrong_config]["per_sample"]
    skipped = [entry for entry in (skip_entry(s) for s in wrong_samples) if entry is not None]
    matched = matched_indices(wrong_samples)
    report: Dict[str, object] = {
        "wrong_config": wrong_config, "real_config": base, "none_config": none_config,
        "n_expected": n_expected, "n_matched": len(matched), "n_skipped": len(skipped), "skipped": skipped,
        "matched_idx": matched, "length_ratio_check": length_ratio_check(wrong_samples),
    }
    real_cell = all_results.get(base)
    none_cell = all_results.get(none_config)
    if real_cell is None or none_cell is None:
        report["real_vs_none"] = {"missing": [name for name, cell in ((base, real_cell), (none_config, none_cell))
                                              if cell is None]}
        return report
    real_samples, none_samples = real_cell["per_sample"], none_cell["per_sample"]
    report["real_vs_none"] = {
        "full_set": paired_summary(real_samples, none_samples),
        "matched_subset": paired_summary(restrict_to(real_samples, matched), restrict_to(none_samples, matched)),
    }
    report["real_vs_wrong_matched_subset"] = paired_summary(restrict_to(real_samples, matched), wrong_samples)
    return report


def d9_report(all_results: Dict[str, dict], n_expected: int) -> Dict[str, object]:
    """{"cells": {wrong_config: cell report}} for every length-matched config in the run (empty if there is none)."""
    return {"cells": {name: cell_report(all_results, name, n_expected) for name in wrong_arm_configs(all_results)}}


def format_cell(report: Dict[str, object]) -> str:
    """Two or three lines for the end-of-run printout."""
    lines = [f"[D9] {report['wrong_config']}: {report['n_matched']}/{report['n_expected']} questions matched, "
             f"{report['n_skipped']} skipped; donor length outside +/-{report['length_ratio_check']['tolerance']:.0%} "
             f"in {report['length_ratio_check']['n_outside_tolerance']} of {report['length_ratio_check']['n_hops']} hops"]
    comparison = report["real_vs_none"]
    if "missing" in comparison:
        lines.append(f"[D9]   real vs none: not reported, missing {comparison['missing']}")
        return "\n".join(lines)
    for label in ("full_set", "matched_subset"):
        summary = comparison[label]
        if summary is None:
            lines.append(f"[D9]   real vs none, {label}: no common scored question")
            continue
        lines.append(f"[D9]   real vs none, {label}: n={summary['n_paired']}, real {summary['accuracy_a']:.1%}, "
                     f"none {summary['accuracy_b']:.1%}, discordant {summary['a_only_correct']}/"
                     f"{summary['b_only_correct']}, McNemar p={summary['mcnemar_exact_p']:.4f}")
    return "\n".join(lines)
