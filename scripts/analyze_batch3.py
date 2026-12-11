"""Analysis of ACL batch 3 (docs/reassessment/RESULTS_LOG.md R-051 and R-053). Reads finished cells; loads no model.

  python scripts/analyze_batch3.py fanin2wiki   # R-051: fan-in on 2Wiki, Qwen2.5 and Qwen3-8B, n=300
  python scripts/analyze_batch3.py deleg2wiki   # R-053: Experiment C on 2Wiki, Qwen2.5, n=100

(The K=3/4 Mistral cells are read by `analyze_fanin_order_k.py scaling --model mistral` (R-052); meankey writes its own summary.)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lakv.acl_io import log_rows, outcomes  # noqa: E402
from lakv.acl_stats import compare_paired, holm  # noqa: E402

MODELS = {"qwen25": ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B"), "qwen3_8b": ("Qwen/Qwen3-8B", "Qwen3-8B")}
TOST_MARGIN = 0.08


def limit_rate(root, model_name, layout, arm, relay, dataset):
    rows = log_rows(root, model_name, layout, arm, relay=relay, dataset=dataset)
    if not rows:
        return None
    return sum(any(r.get(f"hit_limit_agent{i}") for i in range(3)) for r in rows.values()) / len(rows)


def analyse_fanin(args):
    family = {}
    for key, (name, label) in MODELS.items():
        cell = f"p2_fanin_merge_{key}_2wiki_n300"
        data = {arm: outcomes(args.new_root, cell, arm) for arm in ("real", "merge_right_aligned", "real@text", "none")}
        if any(v is None for v in data.values()):
            print(f"{label}: {cell} is not complete yet ({[a for a, v in data.items() if v is None]} missing)")
            continue
        qids = sorted(set.intersection(*[set(v) for v in data.values()]))
        print("=" * 118)
        print(f"{label}, fan-in on 2WikiMultihopQA, K=2, {len(qids)} questions")
        print("=" * 118)
        for arm, v in data.items():
            hit = limit_rate(args.new_root, name, "fanin", arm.split("@")[0], "text" if arm.endswith("@text") else "cache", "2wiki")
            acc = np.mean([v[q] for q in qids])
            print(f"  {arm:<22} {100 * acc:5.1f}%   token-limit hits {'n/a' if hit is None else f'{100 * hit:4.1f}%'}")
        print()
        for a, b, tag, margin in (("merge_right_aligned", "real", "PRIMARY", None), ("merge_right_aligned", "real@text", "secondary", TOST_MARGIN),
                                  ("merge_right_aligned", "none", "secondary", None), ("real", "none", "secondary", None),
                                  ("real@text", "real", "secondary", None)):
            c = compare_paired(data[a], data[b], seed=args.seed, qids=qids)
            print(f"  [{tag}] {a} vs {b}:")
            print("     " + c.line("A", "B", margin=margin))
            if tag == "PRIMARY":
                family[label] = c.p_mcnemar
        print()
    if family:
        print("primary family (right_aligned vs real, one test per model), Holm-adjusted: " +
              ", ".join(f"{k}: {v:.4f}" for k, v in holm(family).items()))
    print("\nReading rule (pre-registered, R-051): right_aligned not better than real on a model = the HotpotQA fix does not replicate there.")


def analyse_deleg(args):
    name, label = MODELS["qwen25"]
    cell = "deleg2_c_qwen25_2wiki"
    arms = ["none", "real", "real_sinks_only", "real_top10_ctx", "real_prefix", "real@text"]
    data = {a: outcomes(args.new_root, cell, a) for a in arms}
    missing = [a for a, v in data.items() if v is None]
    if missing:
        print(f"{cell}: not complete yet, missing {missing}")
        data = {a: v for a, v in data.items() if v is not None}
        if len(data) < 2:
            return
    qids = sorted(set.intersection(*[set(v) for v in data.values()]))
    print("=" * 118)
    print(f"Experiment C on 2Wiki: {label}, delegation v2, {len(qids)} questions")
    print("=" * 118)
    for arm, v in data.items():
        rows = log_rows(args.new_root, name, "delegation_v2", arm.split("@")[0], relay="text" if arm.endswith("@text") else "cache", dataset="2wiki") or {}
        oot = [bool(rows[q].get("hit_max_turns")) for q in qids if q in rows]
        rel = [sum(a["splice"]["relayed_tokens"] for a in rows[q].get("audit_logs", []) if a.get("splice")) for q in qids if q in rows]
        print(f"  {arm:<16} EM {100 * np.mean([v[q] for q in qids]):5.1f}%   relayed tokens/question {np.mean(rel) if rel else float('nan'):6.1f}"
              f"   out of turns {100 * np.mean(oot) if oot else float('nan'):4.1f}%")
    print()
    pairs = [("real_top10_ctx", "real", "PRIMARY"), ("real_sinks_only", "real", "secondary"), ("real_top10_ctx", "real_prefix", "secondary"),
             ("real_top10_ctx", "none", "secondary"), ("real", "none", "secondary"), ("real@text", "real", "secondary"),
             ("real_prefix", "real", "secondary")]
    for a, b, tag in pairs:
        if a in data and b in data:
            c = compare_paired(data[a], data[b], seed=args.seed, qids=qids)
            print(f"  [{tag}] {a} vs {b}:\n     " + c.line("A", "B"))
    print("\nReading rule (pre-registered, R-053): real_top10_ctx vs real is the only confirmatory test; not significant = 'not shown on 2Wiki'.")


def gold_group(titles, gold_titles):
    """child0_only / child1_only / both, for two round-robin children (passage i goes to child i % 2); None if no gold title is found."""
    held = {i % 2 for i, t in enumerate(titles) if t in set(gold_titles)}
    if not held:
        return None
    return "both" if len(held) == 2 else f"child{held.pop()}_only"


def analyse_gold(args):
    """Descriptive subgroup table for R-051: accuracy by which child holds the gold passages."""
    from datasets import load_dataset
    ds = load_dataset("framolfese/2WikiMultihopQA")["validation"]
    arms = ("real", "merge_right_aligned", "real@text", "none")
    print(f"{'model':<12}{'gold held by':<14}{'n':>5}{'concat':>9}{'right-al':>10}{'text':>8}{'none':>8}   right_aligned - concat")
    for key, (_, label) in MODELS.items():
        data = {arm: outcomes(args.new_root, f"p2_fanin_merge_{key}_2wiki_n300", arm) for arm in arms}
        if any(v is None for v in data.values()):
            print(f"{label}: not complete")
            continue
        qids = sorted(set.intersection(*[set(v) for v in data.values()]))
        groups = {q: gold_group(ds[q]["context"]["title"], ds[q]["supporting_facts"]["title"]) for q in qids}
        for g in ("child0_only", "child1_only", "both"):
            sub = [q for q in qids if groups[q] == g]
            if not sub:
                continue
            acc = [100 * np.mean([data[a][q] for q in sub]) for a in arms]
            c = compare_paired(data["merge_right_aligned"], data["real"], seed=args.seed, qids=sub)
            print(f"{label:<12}{g:<14}{len(sub):>5}{acc[0]:>9.1f}{acc[1]:>10.1f}{acc[2]:>8.1f}{acc[3]:>8.1f}   "
                  f"{100 * c.diff:+.1f}pp  CI [{100 * c.ci95[0]:+.1f}, {100 * c.ci95[1]:+.1f}]  {c.a_only}/{c.b_only}  p={c.p_mcnemar:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["fanin2wiki", "deleg2wiki", "gold2wiki"])
    ap.add_argument("--new_root", default=str(ROOT))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"fanin2wiki": analyse_fanin, "deleg2wiki": analyse_deleg, "gold2wiki": analyse_gold}[args.what](args)


if __name__ == "__main__":
    main()
