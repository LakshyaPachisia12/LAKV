"""Checks used by scripts/run_followups.ps1 (R-071 to R-073). CPU only, no model. Exit code 0 = every check passed.

  python scripts/verify_followups.py smoke [--n 10]   after the smoke run of ctrl512_fanin_k4_qwen3_8b_n100
  python scripts/verify_followups.py cell <cell_id>   after a full cell: every arm holds n unique, scored qids
  python scripts/verify_followups.py stream_gate      R-081: Qwen2.5 K = 2 fanin_text_ids reproduces audit_checks' rows

smoke asserts: n unique scored rows per arm; merge_concat scored the same as real on every question (the replay gate);
no row skipped. A cell with no real arm of its own (reencode_*, kivi_ablate_*) is checked by `cell` only.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import verify_acl_queue as base  # noqa: E402
from lakv.acl_io import read_jsonl  # noqa: E402

SMOKE_CELL = "ctrl512_fanin_k4_qwen3_8b_n100"


def smoke(n, cell=SMOKE_CELL):
    base.verify_rows(cell, n=n, smoke=True)
    folder = ROOT / "results" / "matrix_smoke" / cell
    real = {r["qid"]: r["correct"] for r in read_jsonl(folder / "real.jsonl") or []}
    concat = {r["qid"]: r["correct"] for r in read_jsonl(folder / "merge_concat.jsonl") or []}
    differs = [q for q in real if real[q] != concat.get(q)]
    base.check(bool(real) and not differs, f"merge_concat scored like real on all {len(real)} questions  {differs[:5]}")
    rows = read_jsonl(folder / "merge_right_aligned.jsonl") or []
    base.check(all(r.get("skip_reason") is None for r in rows), "merge_right_aligned: no skipped row")


STREAM_LOG = "hotpotqa_fanin_cache_fanin_text_ids_b1_explicit_tok448_seed0.jsonl"   # Qwen2.5, K = 2, frozen c/448
STREAM_REFERENCE = ROOT.parent / "audit_checks" / "logs" / "run_condition" / "Qwen2.5-7B-Instruct_0311af" / STREAM_LOG


def last_rows(path):
    """{qid: the last logged row} of a per-question log (a resumed run can log a question twice; the last row wins)."""
    rows = {}
    for row in read_jsonl(path) or []:
        rows[row["qid"]] = row
    return rows


def aggregator_ids(row):
    agents = row.get("agents") or []
    return agents[-1].get("gen_ids") if agents else None


def stream_gate(new_path, reference_path=STREAM_REFERENCE, qids=range(100)):
    """R-081 gate: fanin_text_ids at K = 2 on Qwen2.5 reproduces audit_checks' fanin_diag_qwen25 rows token for token."""
    new, old = last_rows(new_path), last_rows(reference_path)
    base.check(bool(old), f"reference log exists and has rows: {reference_path}")
    missing = [q for q in qids if q not in new or q not in old]
    base.check(not missing, f"questions 0-{max(qids)} are in both logs  {missing[:5]}")
    differ = [q for q in qids if q in new and q in old
              and (aggregator_ids(new[q]) != aggregator_ids(old[q]) or new[q].get("score") != old[q].get("score"))]
    base.check(not differ, f"aggregator tokens and scores identical on all {len(qids)} questions  {differ[:5]}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["smoke", "cell", "stream_gate"])
    ap.add_argument("cell_id", nargs="?")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--cell", default=SMOKE_CELL, help="smoke only: the cell whose smoke run to check")
    args = ap.parse_args(argv)
    base.failures.clear()
    if args.what == "smoke":
        smoke(args.n, args.cell)
    elif args.what == "stream_gate":
        stream_gate(ROOT / "logs" / "run_condition" / "Qwen2.5-7B-Instruct_0311af" / STREAM_LOG)
    else:
        base.verify_rows(args.cell_id)
    print("PASS" if not base.failures else f"FAIL: {len(base.failures)} check(s)")
    return 1 if base.failures else 0


if __name__ == "__main__":
    sys.exit(main())
