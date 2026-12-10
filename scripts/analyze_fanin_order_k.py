"""Analysis of ACL experiment A (docs/reassessment/RESULTS_LOG.md R-037). Reads finished cells; loads no model.

  python scripts/analyze_fanin_order_k.py order     # merge_*_rev vs the n=300 forward arms, 3 models
  python scripts/analyze_fanin_order_k.py scaling   # K = 3 and 4 children (n=100; --model qwen25|qwen3_8b) against K = 2

order
  Paired by qid, per model and per merge strategy (concat, right_aligned): accuracy forward vs reversed, exact McNemar,
  paired bootstrap CI, TOST at +-5pp on the accuracy difference (right_aligned: the pre-registered invariance test),
  EXACT PREDICTION AGREEMENT between (c0, c1) and (c1, c0) (normalised predicted answer, and the aggregator's raw token ids),
  a paired comparison of the two agreement rates (concat vs right_aligned), and accuracy by which child holds the gold.
scaling
  Accuracy of real, merge_concat, merge_right_aligned, real@text and none for K = 3, 4, with K = 2 taken from the n=300
  cell on the same questions; paired differences; the merge_concat == real gate; and the none arm, which cannot depend on K
  (the aggregator sees no children), as a determinism check across the two K cells.

Roots (the forward K=2 cells were run in the paper2-fanin worktree, the new cells in this one):
  --base_root  default ../paper2-fanin      --new_root default . (this worktree)
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "search"))

from lakv.acl_stats import agreement, compare_paired, exact_mcnemar, wilson  # noqa: E402

MODELS = {   # matrix key -> (HF name, short label)
    "qwen25": ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
    "mistral": ("mistralai/Mistral-7B-Instruct-v0.3", "Mistral-7B"),
    "qwen3_8b": ("Qwen/Qwen3-8B", "Qwen3-8B"),
}
STRATEGIES = {"concat": ("merge_concat", "merge_concat_rev"),
              "right_aligned": ("merge_right_aligned", "merge_right_aligned_rev")}
TOST_MARGIN = 0.05


# ── readers (lakv/acl_io.py) ─────────────────────────────────────────────────────────────────────────────────────

from lakv.acl_io import outcomes, read_jsonl  # noqa: E402,F401
from lakv.acl_io import log_rows as _log_rows  # noqa: E402


def log_rows(root, model_name, arm, relay="cache", n_children=2):
    """{qid: log row} of one fan-in arm's per-question log."""
    return _log_rows(root, model_name, "fanin", arm, relay, n_children)


def aggregator_ids(row):
    return None if row is None or not row.get("agents") else tuple(row["agents"][-1]["gen_ids"])


# ── gold-child groups ────────────────────────────────────────────────────────────────────────────────────────────

def load_hotpot():
    from datasets import load_dataset
    return load_dataset("hotpotqa/hotpot_qa", "distractor")["validation"]


def gold_children(item, k):
    """The set of children (round-robin: passage i goes to child i % k) that hold at least one gold passage."""
    gold = set(item["supporting_facts"]["title"])
    return frozenset(i % k for i, t in enumerate(item["context"]["title"]) if t in gold)


# ── order ────────────────────────────────────────────────────────────────────────────────────────────────────────

def analyse_order(args):
    ds = None if args.no_gold else load_hotpot()
    for key, (name, label) in MODELS.items():
        base_cell, new_cell = f"p2_fanin_merge_{key}_n300", f"p2_fanin_order_{key}_n300"
        print("=" * 118)
        print(f"{label}   forward: {args.base_root}/{base_cell}   reversed: {args.new_root}/{new_cell}")
        print("=" * 118)
        acc, preds, raw = {}, {}, {}
        missing = []
        for strat, (fwd, rev) in STRATEGIES.items():
            for arm, root, cell in ((fwd, args.base_root, base_cell), (rev, args.new_root, new_cell)):
                o = outcomes(root, cell, arm)
                lg = log_rows(root, name, arm)
                if o is None or lg is None:
                    missing.append(arm)
                    continue
                acc[arm] = o
                preds[arm] = {q: r.get("predicted") for q, r in lg.items()}
                raw[arm] = {q: aggregator_ids(r) for q, r in lg.items()}
        if missing:
            print(f"  not available yet: {missing}\n")
            continue
        agree_by_strategy = {}
        for strat, (fwd, rev) in STRATEGIES.items():
            cmp = compare_paired(acc[fwd], acc[rev], seed=args.seed)
            ag = agreement(preds[fwd], preds[rev])
            qs = sorted(set(raw[fwd]) & set(raw[rev]))
            raw_same = sum(1 for q in qs if raw[fwd][q] is not None and raw[fwd][q] == raw[rev][q])
            lo, hi = wilson(raw_same, len(qs))
            agree_by_strategy[strat] = ag["per_question"]
            print(f"  {strat}  (c0,c1) vs (c1,c0)")
            print("    accuracy:  " + cmp.line("forward", "reversed", TOST_MARGIN if strat == "right_aligned" else None))
            print(f"    exact prediction agreement: {ag['agree']}/{ag['n']} = {100*ag['rate']:.1f}%  "
                  f"[{100*ag['ci95'][0]:.1f}, {100*ag['ci95'][1]:.1f}]    "
                  f"raw aggregator token ids identical: {raw_same}/{len(qs)} = {100*raw_same/max(1,len(qs)):.1f}%  "
                  f"[{100*lo:.1f}, {100*hi:.1f}]")
        a, b = agree_by_strategy["concat"], agree_by_strategy["right_aligned"]
        qs = sorted(set(a) & set(b))
        ra_only = sum(1 for q in qs if b[q] and not a[q])        # agrees under right_aligned but not under concat
        cc_only = sum(1 for q in qs if a[q] and not b[q])
        print(f"  agreement, right_aligned vs concat (paired on questions): {ra_only}/{cc_only} one-sided agreements, "
              f"exact p={exact_mcnemar(ra_only, cc_only):.4f}")
        if ds is not None:
            print("  accuracy by which child holds the gold passage(s)  [forward -> reversed]")
            groups = {"child0_only": [], "child1_only": [], "both": []}
            for q in sorted(acc["merge_concat"]):
                g = gold_children(ds[q], 2)
                groups["both" if g == {0, 1} else ("child0_only" if g == {0} else "child1_only")].append(q) if g else None
            for gname, qs in groups.items():
                cells = []
                for strat, (fwd, rev) in STRATEGIES.items():
                    for arm in (fwd, rev):
                        v = [acc[arm][q] for q in qs if acc[arm].get(q) is not None]
                        cells.append(f"{arm.replace('merge_', ''):<20}{sum(v):>3}/{len(v):<3}{100*sum(v)/max(1,len(v)):5.1f}%")
                print(f"    {gname:<12} n={len(qs):<4} " + "  ".join(cells))
        print()
    print("Reading guide (pre-registered, R-037): right_aligned should be order-invariant (TOST equivalent, agreement ~100%,\n"
          "differences only from floating-point summation order); concat should not be (McNemar p<0.05, accuracy by gold child\n"
          "flips between forward and reversed). Subgroup rows are descriptive.")


# ── scaling ──────────────────────────────────────────────────────────────────────────────────────────────────────

def analyse_scaling(args):
    name, label = MODELS[args.model]
    ds = None if args.no_gold else load_hotpot()
    ref_cell = f"p2_fanin_merge_{args.model}_n300"
    ref = {arm: outcomes(args.base_root, ref_cell, arm) for arm in ("real", "merge_concat", "merge_right_aligned", "real@text")}
    data = {}   # (K, arm) -> {qid: 0/1}
    for k in (3, 4):
        cell = f"p2_fanin_k{k}_{args.model}_n100"
        for arm in ("real", "merge_concat", "merge_right_aligned", "real@text", "none"):
            o = outcomes(args.new_root, cell, arm)
            if o is not None:
                data[(k, arm)] = o
    ks = [k for k in (3, 4) if all((k, a) in data for a in ("real", "merge_concat", "merge_right_aligned", "real@text", "none"))]
    if not ks:
        print("no complete K=3 / K=4 cell found yet")
        return
    qids = sorted(set.intersection(*[set(data[(k, "real")]) for k in ks]))
    for arm, o in ref.items():
        if o is not None:
            data[(2, arm)] = {q: o[q] for q in qids if q in o}
    # the none arm cannot depend on K (no children reach the aggregator): use K=3's as the shared reference
    data[(2, "none")] = data[(ks[0], "none")]
    print("=" * 118)
    print(f"{label}, HotpotQA, K children, n={len(qids)} questions (K=2 = the n=300 cell restricted to these questions)")
    print("=" * 118)
    print(f"{'arm':<22}" + "".join(f"{'K='+str(k):>16}" for k in (2, *ks)))
    for arm in ("real", "merge_concat", "merge_right_aligned", "real@text", "none"):
        cells = []
        for k in (2, *ks):
            o = data.get((k, arm))
            v = [o[q] for q in qids if o and o.get(q) is not None]
            cells.append(f"{sum(v):>3}/{len(v):<3}{100*sum(v)/max(1,len(v)):5.1f}%" if v else "n/a")
        print(f"{arm:<22}" + "".join(f"{c:>16}" for c in cells))
    print("\ngates:")
    for k in ks:
        gate = sum(1 for q in qids if data[(k, "merge_concat")].get(q) != data[(k, "real")].get(q))
        print(f"  K={k}: merge_concat differs from real on {gate} of {len(qids)} questions (want 0)")
    if len(ks) == 2:
        same = sum(1 for q in qids if data[(ks[0], "none")].get(q) == data[(ks[1], "none")].get(q))
        print(f"  none is K-independent: K={ks[0]} and K={ks[1]} agree on {same} of {len(qids)} questions (want all)")
    print("\npaired differences (95% CI by paired bootstrap, exact McNemar):")
    for k in (2, *ks):
        for a, b in (("merge_right_aligned", "merge_concat"), ("merge_right_aligned", "real@text"),
                     ("merge_right_aligned", "none"), ("merge_concat", "none")):
            if (k, a) in data and (k, b) in data:
                c = compare_paired(data[(k, a)], data[(k, b)], seed=args.seed, qids=qids)
                if c:
                    print(f"  K={k}  {a} - {b}:  " + c.line("A", "B"))
        print()
    if ds is not None:
        print("right_aligned - merge_concat by how many children hold the gold passages (descriptive):")
        for k in ks:
            for label_, test in (("gold in one child", lambda g: len(g) == 1), ("gold in several", lambda g: len(g) > 1)):
                sub = [q for q in qids if test(gold_children(ds[q], k))]
                c = compare_paired(data[(k, "merge_right_aligned")], data[(k, "merge_concat")], seed=args.seed, qids=sub)
                if c:
                    print(f"  K={k} {label_:<18} " + c.line("RA", "concat"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["order", "scaling"])
    ap.add_argument("--base_root", default=str(ROOT.parent / "paper2-fanin"))
    ap.add_argument("--new_root", default=str(ROOT))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", choices=list(MODELS), default="qwen25", help="scaling only: which model's K cells to read")
    ap.add_argument("--no_gold", action="store_true", help="skip the gold-child breakdown (no dataset needed)")
    args = ap.parse_args()
    (analyse_order if args.what == "order" else analyse_scaling)(args)


if __name__ == "__main__":
    main()
