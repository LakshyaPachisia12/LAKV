"""The pre-registered tests of R-067 (KIVI 4-bit x right-aligned fan-in). Reads finished cells; loads no model.

  python scripts/analyze_kivi_fanin.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lakv.acl_io import log_rows, outcomes  # noqa: E402
from lakv.acl_stats import agreement, compare_paired, holm  # noqa: E402

MODELS = {"qwen25": ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B"), "qwen3_8b": ("Qwen/Qwen3-8B", "Qwen3-8B")}
ARMS = ("real", "merge_concat", "merge_right_aligned", "merge_right_aligned_rev", "merge_concat_kivi",
        "merge_right_aligned_kivi", "merge_right_aligned_kivi_rev")
MARGIN = 0.05
MAX_AGREEMENT_DROP = 0.03


def accuracy_verdict(cmp, holm_p):
    """R-067's reading rule for the primary test of one model."""
    if cmp.equivalent(MARGIN):
        return "PRESERVED (equivalent within 5 points)"
    if holm_p < 0.05 and cmp.diff < 0:
        return "COST (significantly worse)"
    return "INCONCLUSIVE"


def commutes(kivi_rate, plain_rate, order_cmp):
    """R-067: order does not matter after quantization if forward and reversed are equivalent in accuracy and agree on
    answers about as often as the unquantized pair does."""
    return order_cmp.equivalent(MARGIN) and kivi_rate >= plain_rate - MAX_AGREEMENT_DROP


def analyse(root, seed):
    primary, results = {}, {}
    for key, (name, label) in MODELS.items():
        cell = f"kivi_fanin_{key}_n300"
        data = {arm: outcomes(root, cell, arm) for arm in ARMS}
        missing = [arm for arm, v in data.items() if v is None]
        if missing:
            print(f"{label}: {cell} is not complete yet (missing {missing})")
            continue
        qids = sorted(set.intersection(*[set(v) for v in data.values()]))
        print("=" * 100)
        print(f"{label}, fan-in on HotpotQA, K=2, {len(qids)} questions")
        for arm in ARMS:
            print(f"  {arm:<30} {100 * np.mean([data[arm][q] for q in qids]):5.1f}%")

        def pair(a, b):
            return compare_paired(data[a], data[b], seed=seed, qids=qids)

        main_cmp = pair("merge_right_aligned_kivi", "merge_right_aligned")
        results[label] = main_cmp
        primary[label] = main_cmp.p_mcnemar
        print("\n  [PRIMARY] " + main_cmp.line("kivi", "bf16", margin=MARGIN))

        preds = {}
        for arm in ("merge_right_aligned", "merge_right_aligned_rev", "merge_right_aligned_kivi",
                    "merge_right_aligned_kivi_rev"):
            rows = log_rows(root, name, "fanin", arm) or {}
            preds[arm] = {q: rows[q]["predicted"] for q in qids if q in rows}
        plain = agreement(preds["merge_right_aligned"], preds["merge_right_aligned_rev"])
        kivi = agreement(preds["merge_right_aligned_kivi"], preds["merge_right_aligned_kivi_rev"])
        order_cmp = pair("merge_right_aligned_kivi", "merge_right_aligned_kivi_rev")
        print("  [ORDER]   " + order_cmp.line("forward", "reversed", margin=MARGIN))
        print(f"            same answer, forward vs reversed: kivi {100 * kivi['rate']:.1f}%, bf16 {100 * plain['rate']:.1f}%"
              f" -> {'COMMUTES' if commutes(kivi['rate'], plain['rate'], order_cmp) else 'not shown to commute'}")

        for a, b in (("merge_right_aligned_kivi", "merge_concat_kivi"), ("merge_concat_kivi", "merge_concat"),
                     ("merge_right_aligned", "merge_concat")):
            print(f"  [secondary] {a} vs {b}:\n     " + pair(a, b).line("A", "B"))
        logs = log_rows(root, name, "fanin", "merge_right_aligned_kivi") or {}
        ratios = [m["original_bytes"] / m["compressed_bytes"] for r in logs.values()
                  for m in r.get("audit_logs", []) if m.get("compression")]
        if ratios:
            print(f"  compression ratio: {np.mean(ratios):.2f}x")
        print()
    if primary:
        adjusted = holm(primary)
        for label, p in adjusted.items():
            print(f"{label}: Holm p = {p:.4f} -> {accuracy_verdict(results[label], p)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    analyse(args.root, args.seed)


if __name__ == "__main__":
    main()
