"""Checks used by scripts/run_kivi_fanin.ps1. CPU only, no model. Exit code 0 = every check passed, 1 = a check failed.

  python scripts/verify_kivi_fanin.py smoke [--n 10]   after the 10-question smoke run of kivi_fanin_qwen25_n300
  python scripts/verify_kivi_fanin.py cell <cell_id>   after a full cell: every arm holds n unique, scored qids

smoke asserts: n rows per arm with no skip / NaN / empty prediction; merge_concat == real on every question (the replay
gate); the _kivi arms really quantized (compression logged, ratio between 3x and 4.05x) and the others did not; the _rev
arms merged the children as [1, 0]; merge_right_aligned_kivi gets at least one question right (4-bit has collapsed to
noise before: B_int4).
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import verify_acl_queue as base  # noqa: E402
from harness.fanin_arms import KIVI_MODE, MERGE_KIVI_ARMS  # noqa: E402
from lakv.acl_io import log_rows, read_jsonl  # noqa: E402

SMOKE_CELL = "kivi_fanin_qwen25_n300"
MIN_RATIO, MAX_RATIO = 3.0, 4.05


def smoke(n):
    cell = base.matrix_cells()[SMOKE_CELL]
    logs = {}
    for arm in cell["arms"]:
        logs[arm] = base.first_n(log_rows(ROOT, base.QWEN25, "fanin", arm), n)
        if not base.row_hygiene(arm, logs[arm], n):
            return
    real, concat = logs["real"], logs["merge_concat"]
    differs = [q for q in real if real[q]["predicted"] != concat.get(q, {}).get("predicted")]
    base.check(not differs, f"merge_concat prediction == real on all {n} questions  {differs[:5]}")
    for arm in cell["arms"]:
        if arm == "real":
            continue
        merged = base.merge_logs(logs[arm])
        if not base.check(all(merged), f"{arm}: every row has a merge log"):
            continue
        if arm in MERGE_KIVI_ARMS:
            ratios = [m["original_bytes"] / m["compressed_bytes"] for m in merged if m.get("compression") == KIVI_MODE]
            base.check(len(ratios) == n and all(MIN_RATIO <= r <= MAX_RATIO for r in ratios),
                       f"{arm}: {len(ratios)}/{n} rows quantized, ratio "
                       f"{min(ratios, default=0):.2f}-{max(ratios, default=0):.2f}x")
        else:
            base.check(not any("compression" in m for m in merged), f"{arm}: not quantized")
        want = [1, 0] if arm.endswith("_rev") else [0, 1]
        base.check(all(m["child_order"] == want for m in merged), f"{arm}: child order {want}")
    rows = read_jsonl(ROOT / "results" / "matrix_smoke" / SMOKE_CELL / "merge_right_aligned_kivi.jsonl") or []
    correct = sum(bool(r.get("correct")) for r in rows)
    base.check(correct >= 1, f"merge_right_aligned_kivi: {correct}/{len(rows)} correct (0 would mean 4-bit noise)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["smoke", "cell"])
    ap.add_argument("cell_id", nargs="?")
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args(argv)
    base.failures.clear()
    if args.what == "smoke":
        smoke(args.n)
    else:
        base.verify_rows(args.cell_id)
    print("PASS" if not base.failures else f"FAIL: {len(base.failures)} check(s)")
    return 1 if base.failures else 0


if __name__ == "__main__":
    sys.exit(main())
