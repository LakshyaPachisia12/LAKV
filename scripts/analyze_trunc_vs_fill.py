"""Qwen3-8B on 2Wiki: is the cost of fill15 information loss at the tail, or the zero fill itself? (R-040). No model.

  python scripts/analyze_trunc_vs_fill.py --new_run <results dir>/run_*/experiment_results.json

fill15 zeroes the last 15% of the relayed cache; fill15+mask zeroes it and hides those slots from attention (the content is
gone, the positions stay); trunc15 cuts the last 15% off (content gone, later positions shift). If the masked fill and the
truncation score alike, the loss is the tail's information, not the zeros.

Gate first: the three arms the earlier run (v13_s3, git c0802cb1d0) also had -- A_nopass, fill15, fill15_maskzero -- must give the
SAME per-question outcomes in the new run, otherwise the code has drifted and nothing below is paired on equal footing.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from lakv.acl_stats import compare_paired, holm  # noqa: E402

REF_DEFAULT = ROOT.parent / "matrix-runner" / "results" / "v13_s3" / "run_20261119_180233" / "experiment_results.json"
REAL, FILL, MASKED, TRUNC = ("A_nopass", "A_nopass_audit_real_fill15", "A_nopass_audit_real_fill15_maskzero",
                             "A_nopass_audit_real_trunc15")
EQUIVALENCE_MARGIN = 0.10


def flags(results, cfg):
    if cfg not in results:
        return None
    return {s["idx"]: (None if s.get("skipped") else int(bool(s["correct"]))) for s in results[cfg]["per_sample"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new_run", required=True)
    ap.add_argument("--ref_run", default=str(REF_DEFAULT))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    new = json.load(open(args.new_run, encoding="utf-8"))
    ref = json.load(open(args.ref_run, encoding="utf-8"))
    print("gate: the new run reproduces the earlier run's outcomes (same questions, same arms)")
    gate_ok = True
    for cfg in (REAL, FILL, MASKED):
        a, b = flags(new, cfg), flags(ref, cfg)
        if a is None or b is None:
            print(f"  {cfg}: missing in {'new' if a is None else 'reference'} run")
            gate_ok = False
            continue
        shared = sorted(set(a) & set(b))
        diff = [q for q in shared if a[q] != b[q]]
        gate_ok &= not diff
        print(f"  {cfg:<38} {len(shared)} shared questions, {len(diff)} differ {diff[:8] if diff else ''}")
    print(f"  GATE {'PASSED' if gate_ok else 'FAILED: do not read the comparisons below as pre-registered'}\n")
    data = {c: flags(new, c) for c in (REAL, FILL, MASKED, TRUNC)}
    for c, o in data.items():
        if o is not None:
            v = [x for x in o.values() if x is not None]
            print(f"  {c:<38} {sum(v):>3}/{len(v)} = {100*sum(v)/len(v):5.1f}%")
    if data[TRUNC] is None:
        print("trunc15 arm missing")
        return
    print()
    p = {}
    for a, b, tag in ((TRUNC, MASKED, "PRIMARY"), (TRUNC, FILL, "secondary"), (TRUNC, REAL, "secondary"), (MASKED, REAL, "secondary")):
        c = compare_paired(data[a], data[b], seed=args.seed)
        print(f"  [{tag}] {a.replace('A_nopass_audit_real_', '').replace('A_nopass', 'real')} vs "
              f"{b.replace('A_nopass_audit_real_', '').replace('A_nopass', 'real')}:")
        print("     " + c.line("A", "B", margin=EQUIVALENCE_MARGIN if tag == "PRIMARY" else None))
        p[f"{a} - {b}"] = c.p_mcnemar
    print("\n  Holm over the four tests: " + ", ".join(f"{k.replace('A_nopass_audit_real_', '')}: {v:.4f}" for k, v in holm(p).items()))
    print("\nReading guide (pre-registered, R-040): trunc15 ~ fill15+mask (equivalent within +-10pp) means the loss is the tail's information;\n"
          "trunc15 clearly above fill15+mask means zero positions still hurt after masking (position or numeric side effects).")


if __name__ == "__main__":
    main()
