"""The list of questions an experiment skipped, and why (written as skipped_questions.json next to the results).

A question is skipped when an arm could not be run on it: a length-matched donor does not exist for it, or the
GPU ran out of memory. The per-sample records already say so (`skipped` / `oom_skipped`); this module only collects
them into one file, so nobody has to open experiment_results.json to find out which questions an arm lost.
"""

from typing import Dict, List


def skip_entry(sample: dict):
    """One entry for a per-sample record that was skipped, or None if the sample was scored."""
    if sample.get("skipped"):
        return {"idx": sample["idx"], "question": sample.get("question"), "kind": "donor_unavailable",
                "reason": sample.get("skip_reason")}
    if sample.get("oom_skipped"):
        return {"idx": sample["idx"], "question": sample.get("question"), "kind": "out_of_memory",
                "reason": "out of memory"}
    return None


def skipped_questions_report(all_results: Dict[str, dict], n_expected: int) -> dict:
    """{"n_expected": n, "configs": {config: {"n_skipped": k, "skipped": [entries]}}}.

    Every config appears, with n_skipped 0 when nothing was skipped, so a missing config means "not run", not
    "nothing skipped". Keys that are not configs (a reserved "_run_metadata") are ignored.
    """
    configs: Dict[str, dict] = {}
    for config_name, result in all_results.items():
        if config_name.startswith("_") or "per_sample" not in result:
            continue
        entries: List[dict] = []
        for sample in result["per_sample"]:
            entry = skip_entry(sample)
            if entry is not None:
                entries.append(entry)
        configs[config_name] = {"n_skipped": len(entries), "skipped": entries}
    return {"n_expected": n_expected, "configs": configs}
