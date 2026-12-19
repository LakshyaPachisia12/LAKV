"""Experiment 1 (RESULTS_LOG R-094) checks that must pass before a result is read. CPU only, loads no model.

  python scripts/verify_exp1.py children         every x1_* cell has the saved children of all its questions (K = 3 after the x1_real_k3_* cells)
  python scripts/verify_exp1.py smoke            results/matrix_smoke/x1_smoke_qwen25_k4: 10 scored rows per arm and the gates
  python scripts/verify_exp1.py cell <cell id>   results/matrix/<cell>: every arm scored on every question and the gates

Gates (pre-registered): merge_concat gives the imported real arm's outcome on every question; the joint block-diagonal arms give the
rebuilt-cache merges' generated tokens on at least 97% of questions (smoke: 9 of 10); the two routes to the sink-stripped merge agree
on at least 97%, and fanin_joint_ctx (full causal attention, my own mask path) gives fanin_text_ids' tokens on at least 97%. A failed gate means the joint path is not the computation it claims to be, so the decomposition is not read.
"""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_exp1 as ae  # noqa: E402
from lakv.acl_io import outcomes  # noqa: E402

MATRIX = yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text(encoding="utf-8"))
CELLS = {c["id"]: c for c in MATRIX["cells"]}
GATE_PAIRS = (("fanin_joint_concat", "merge_concat"), ("fanin_joint_ra", "merge_right_aligned"),
              ("fanin_joint_ra_nosink4", "merge_right_aligned_nosink4"), ("fanin_joint_ctx", "fanin_text_ids"))


def model_name(cell):
    return MATRIX["models"][cell["model"]]["name"]


def n_children(cell):
    return cell.get("overrides", {}).get("n_children", 2)


def check_children() -> list:
    from lakv.acl_io import read_jsonl, log_path
    problems = []
    for cid, cell in CELLS.items():
        if not cid.startswith("x1_") or "_real_" in cid:
            continue
        rows = read_jsonl(log_path(ROOT, model_name(cell), "fanin", "real", n_children=n_children(cell)))
        last = {r["qid"]: r for r in rows or []}
        first, lastq = cell["qid_range"]
        lacking = [q for q in range(first, lastq + 1) if q not in last or last[q].get("skip_reason") is not None]
        print(f"  {cid:<24} children present for {cell['n'] - len(lacking)}/{cell['n']} questions")
        if lacking:
            problems.append(f"{cid}: no children for questions {lacking[:5]}...")
    return problems


def check_cell(cid: str, folder_root: Path, want_n: int, min_agreement: float, min_identical_smoke=None) -> list:
    cell = CELLS[cid]
    problems = []
    arms = {}
    for arm in cell["arms"]:
        path = folder_root / cid / (arm.replace("@", "_") + ".jsonl")
        from lakv.acl_io import read_jsonl
        rows = read_jsonl(path)
        if rows is None:
            problems.append(f"{cid}/{arm}: no results file")
            continue
        arms[arm] = {r["qid"]: r["correct"] for r in rows}
        scored = [v for v in arms[arm].values() if v is not None]
        print(f"  {arm:<30} {len(arms[arm])} rows, {len(scored)} scored, {sum(scored)} correct")
        if len(scored) != want_n:
            problems.append(f"{cid}/{arm}: {len(scored)} scored rows, want {want_n}")
    real = ae.real_outcomes(ROOT, model_name(cell), n_children(cell))
    if real is not None and "merge_concat" in arms:
        differing = [q for q in arms["merge_concat"] if real.get(q) != arms["merge_concat"][q]]
        print(f"  GATE merge_concat == imported real: {len(differing)} differing")
        if differing:
            problems.append(f"{cid}: merge_concat differs from the real arm on questions {differing[:5]}")
    for joint, rebuilt in GATE_PAIRS:
        if joint not in arms or rebuilt not in arms:
            continue
        t = ae.token_agreement(ROOT, model_name(cell), n_children(cell), joint, rebuilt)
        if t is None:
            problems.append(f"{cid}: no per-question logs for {joint} or {rebuilt}")
            continue
        # only the questions of this run (smoke runs share the log files with the full run)
        print(f"  GATE {joint} tokens == {rebuilt}: {t['identical']}/{t['n']} ({t['rate']:.3f})")
        ok = (t["identical"] >= min_identical_smoke) if min_identical_smoke is not None else t["rate"] >= min_agreement
        if not ok:
            problems.append(f"{cid}: {joint} agrees with {rebuilt} on only {t['identical']}/{t['n']} questions")
    return problems


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit(__doc__)
    mode = argv[0]
    if mode == "children":
        problems = check_children()
    elif mode == "smoke":
        problems = check_cell("x1_smoke_qwen25_k4", ROOT / "results" / "matrix_smoke", 10, 0.9, min_identical_smoke=9)
    elif mode == "cell" and len(argv) == 2 and argv[1] in CELLS:
        cell = CELLS[argv[1]]
        problems = check_cell(argv[1], ROOT / "results" / "matrix", cell["n"], ae.GATE_TOKEN_AGREEMENT)
    else:
        raise SystemExit(__doc__)
    for p in problems:
        print("PROBLEM", p)
    print("FAIL" if problems else "OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
