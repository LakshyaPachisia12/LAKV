"""Compare two experiment run directories arm by arm, paired by question index (scripts/compare_runs.py).

Built for "the new penalty-1.0 run against the saved penalty-1.05 run": the same questions in both runs, so each arm
is compared with exact McNemar on the questions both runs scored. Read-only: nothing is written into a run directory.
Tested in tests/test_compare_runs.py. No model, no GPU.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from harness.relay_scripts import CELL_ARMS
from lakv.stats import _align_by_idx, mcnemar_test

FINAL_FILE = "experiment_results.json"
PARTIAL_FILE = "experiment_results.partial.json"
RLM_FILE = "transcripts.json"

# The RLM script (scripts/rlm_repl_kv_check.py) writes one record list per channel into transcripts.json. These are the
# channels that play the part of the chain's arms; "text" and "mismatched" have no chain counterpart in the headline cells.
RLM_ARMS = {
    "real": "kv",
    "none": "kv_audit_dropped",
    "wrong": "kv_audit_length_matched",
    "zeroed": "kv_audit_zeroed",
    "random": "kv_audit_random",
    "mismatched": "kv_audit_mismatched",
    "text": "text",
}
# The chain's arms for the v2 pilots: the three headline arms plus the others a v2 cell runs.
CHAIN_ARMS = {
    **CELL_ARMS,
    "zeroed": "A_nopass_audit_zeroed",
    "random": "A_nopass_audit_random",
    "filler_a": "A_nopass_audit_filler_a",
    "filler_b": "A_nopass_audit_filler_b",
}
ALL_ARMS = list(dict.fromkeys(list(CHAIN_ARMS) + list(RLM_ARMS)))


def rlm_cells(transcripts: dict) -> Dict[str, dict]:
    """transcripts.json of the RLM script as {channel: {summary, per_sample}}, the shape the chain results have.

    A record's `em` is the correctness the McNemar test pairs on; `hit_max_turns` (a session that ran out of turns
    without answering) is kept so timeouts can be compared too. A skipped session stays skipped."""
    cells: Dict[str, dict] = {}
    for channel, records in transcripts["records"].items():
        samples = []
        for record in records:
            sample = {"idx": record["idx"], "correct": record.get("em"), "f1": record.get("f1"),
                      "hit_max_turns": bool(record.get("hit_max_turns", False)),
                      "llm_query_calls": record.get("llm_query_calls")}
            if record.get("skipped"):
                sample["skipped"] = True
            samples.append(sample)
        cells[channel] = {"summary": transcripts.get("summary", {}).get(channel, {}), "per_sample": samples}
    return cells


def detect_layout(run_dir: Path) -> str:
    """"chain" for a directory with experiment_results(.partial).json, "rlm" for one with only transcripts.json."""
    run_dir = Path(run_dir)
    if (run_dir / FINAL_FILE).exists() or (run_dir / PARTIAL_FILE).exists():
        return "chain"
    if (run_dir / RLM_FILE).exists():
        return "rlm"
    raise FileNotFoundError(f"{run_dir} has none of {FINAL_FILE}, {PARTIAL_FILE}, {RLM_FILE}")


def load_results(run_dir: Path, allow_partial: bool = False) -> Dict[str, dict]:
    """The {config: {summary, per_sample}} of a finished run directory.

    A directory with only the partial file is a run that has not finished (or is still running): refused unless
    `allow_partial` is set, so a live run is never compared by accident.
    """
    run_dir = Path(run_dir)
    final = run_dir / FINAL_FILE
    partial = run_dir / PARTIAL_FILE
    if final.exists():
        path = final
    elif allow_partial and partial.exists():
        path = partial
    elif partial.exists():
        raise FileNotFoundError(f"{run_dir} has no {FINAL_FILE}, only {PARTIAL_FILE}: the run has not finished "
                                f"(pass --allow_partial to read it anyway)")
    elif (run_dir / RLM_FILE).exists():
        with open(run_dir / RLM_FILE, encoding="utf-8") as handle:
            return rlm_cells(json.load(handle))
    else:
        raise FileNotFoundError(f"{run_dir} has neither {FINAL_FILE} nor {PARTIAL_FILE} nor {RLM_FILE}")
    with open(path, encoding="utf-8") as handle:
        results = json.load(handle)
    return {name: value for name, value in results.items() if not name.startswith("_")}


def mean_or_none(values: Sequence[float]) -> Optional[float]:
    if len(values) == 0:
        return None
    return sum(values) / len(values)


def timeout_counts(pairs) -> Optional[Dict[str, object]]:
    """How many paired RLM sessions ran out of turns in the old and the new run (None for chain cells, which have none)."""
    if not pairs or "hit_max_turns" not in pairs[0][0]:
        return None
    old_timeouts = sum(1 for old, _new in pairs if old.get("hit_max_turns"))
    new_timeouts = sum(1 for _old, new in pairs if new.get("hit_max_turns"))
    return {"timeouts_old": old_timeouts, "timeouts_new": new_timeouts,
            "timeout_rate_old": old_timeouts / len(pairs), "timeout_rate_new": new_timeouts / len(pairs)}


def compare_arm(old_cell: Optional[dict], new_cell: Optional[dict]) -> Dict[str, object]:
    """Old vs new for one arm, on the questions both runs scored (matched by `idx`, skipped questions never pair).

    old_only / new_only are the discordant counts: questions correct in one run and wrong in the other.
    """
    if old_cell is None or new_cell is None:
        missing = [name for name, cell in (("old", old_cell), ("new", new_cell)) if cell is None]
        return {"missing_in": missing}
    old_samples = old_cell["per_sample"]
    new_samples = new_cell["per_sample"]
    pairs = _align_by_idx(old_samples, new_samples)
    entry: Dict[str, object] = {"n_old": len(old_samples), "n_new": len(new_samples), "n_paired": len(pairs)}
    if len(pairs) == 0:
        entry["error"] = "no question was scored in both runs"
        return entry
    test = mcnemar_test(old_samples, new_samples)
    n_correct_old = test.n_both_correct + test.n_a_only
    n_correct_new = test.n_both_correct + test.n_b_only
    timeouts = timeout_counts(pairs)
    f1_old = [old["f1"] for old, _new in pairs if old.get("f1") is not None]
    f1_new = [new["f1"] for _old, new in pairs if new.get("f1") is not None]
    entry.update({
        "accuracy_old": n_correct_old / len(pairs),
        "accuracy_new": n_correct_new / len(pairs),
        "both_correct": test.n_both_correct,
        "both_wrong": test.n_both_wrong,
        "old_only_correct": test.n_a_only,
        "new_only_correct": test.n_b_only,
        "n_discordant": test.n_discordant,
        "mcnemar_exact_p": test.p_value,
        "mean_f1_old": mean_or_none(f1_old),
        "mean_f1_new": mean_or_none(f1_new),
    })
    if timeouts is not None:
        entry.update(timeouts)
    return entry


def compare_runs(old_results: Dict[str, dict], new_results: Dict[str, dict], arms: Sequence[str],
                 arm_configs: Optional[Dict[str, str]] = None) -> Dict[str, dict]:
    """compare_arm for each named arm of the cell, keyed by arm name.

    arm_configs maps an arm name to its config (chain: CELL_ARMS, the default; RLM: RLM_ARMS)."""
    arm_configs = arm_configs if arm_configs is not None else CELL_ARMS
    report: Dict[str, dict] = {}
    for arm in arms:
        config = arm_configs[arm]
        entry = compare_arm(old_results.get(config), new_results.get(config))
        entry["config"] = config
        report[arm] = entry
    return report


def format_percent(value: Optional[float]) -> str:
    if value is None:
        return "-"
    return f"{100 * value:5.1f}%"


def format_report(report: Dict[str, dict], old_label: str, new_label: str) -> str:
    """A small text table: one line per arm."""
    lines: List[str] = [f"old = {old_label}", f"new = {new_label}", ""]
    header = (f"{'arm':<6} {'paired':>6} {'acc old':>8} {'acc new':>8} {'old only':>9} {'new only':>9} "
              f"{'McNemar p':>10} {'F1 old':>7} {'F1 new':>7}")
    lines.append(header)
    for arm, entry in report.items():
        if "missing_in" in entry:
            where = " and ".join(entry["missing_in"])
            lines.append(f"{arm:<6} config {entry['config']} is missing in the {where} run")
            continue
        if "error" in entry:
            lines.append(f"{arm:<6} {entry['error']}")
            continue
        lines.append(f"{arm:<6} {entry['n_paired']:>6} {format_percent(entry['accuracy_old']):>8} "
                     f"{format_percent(entry['accuracy_new']):>8} {entry['old_only_correct']:>9} "
                     f"{entry['new_only_correct']:>9} {entry['mcnemar_exact_p']:>10.4f} "
                     f"{format_percent(entry['mean_f1_old']):>7} {format_percent(entry['mean_f1_new']):>7}")
    lines.append("")
    lines.append("old only / new only = discordant questions: correct in that run and wrong in the other.")
    timeout_lines = [f"{arm:<6} timeouts old {entry['timeouts_old']}/{entry['n_paired']} "
                     f"({entry['timeout_rate_old']:.0%}), new {entry['timeouts_new']}/{entry['n_paired']} "
                     f"({entry['timeout_rate_new']:.0%})" for arm, entry in report.items() if "timeouts_old" in entry]
    if timeout_lines:
        lines.append("RLM sessions that ran out of turns without answering (counted as wrong above):")
        lines.extend(timeout_lines)
    return "\n".join(lines)
