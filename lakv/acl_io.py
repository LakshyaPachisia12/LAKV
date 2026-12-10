"""Readers for finished matrix cells and their per-question logs (ACL-main analyses). No model is loaded.

Paths are found with the harness's own naming code (harness.condition_plan / condition_runner), so a changed settings tag
or log name is caught instead of silently reading nothing."""
import json
from pathlib import Path
from typing import Dict, Optional


def read_jsonl(path) -> Optional[list]:
    if not Path(path).exists():
        return None
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def outcomes(results_root, cell: str, arm: str) -> Optional[Dict[int, Optional[int]]]:
    """{qid: correct (0/1/None)} of one arm of one cell, or None if the file is missing."""
    rows = read_jsonl(Path(results_root) / "results" / "matrix" / cell / (arm.replace("@", "_") + ".jsonl"))
    return None if rows is None else {r["qid"]: r["correct"] for r in rows}


def log_path(root, model_name: str, layout: str, arm: str, relay: str = "cache", n_children: int = 2,
             dataset: str = "hotpotqa") -> Path:   # dataset: the harness's matrix key, hotpotqa or 2wiki
    import sys
    here = Path(__file__).resolve().parent.parent
    for p in (str(here), str(here / "search")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from harness.condition_plan import make_plan
    from harness.condition_runner import condition_log_path
    from hp_common import load_frozen
    settings = {k: v for k, v in load_frozen(model_name, relay).items() if not k.startswith("_")}
    params = {"model": model_name, "dataset": dataset, "layout": layout, "relay": relay, "arm": arm, **settings}
    if n_children != 2:
        params["n_children"] = n_children
    return condition_log_path(make_plan(params), 0, Path(root) / "logs" / "run_condition")


def log_rows(root, model_name: str, layout: str, arm: str, relay: str = "cache", n_children: int = 2,
             dataset: str = "hotpotqa") -> Optional[Dict[int, dict]]:
    rows = read_jsonl(log_path(root, model_name, layout, arm, relay, n_children, dataset))
    return None if rows is None else {r["qid"]: r for r in rows}
