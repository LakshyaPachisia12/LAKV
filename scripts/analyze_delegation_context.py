"""Analysis of ACL experiment C and of N5a (docs/reassessment/RESULTS_LOG.md R-038, R-039). Reads finished cells; no model.

  python scripts/analyze_delegation_context.py c      # Qwen2.5, n=100: none / real / sinks_only / top10_ctx / prefix
  python scripts/analyze_delegation_context.py n5a    # real_context (the sub-call's context WITHOUT its answer), 3 models

What each arm splices into the root's cache after a sub-call (answer = the sub-call's generated tokens, context = its prompt):
  none            nothing                                real            the answer region
  real_sinks_only first 8 tokens + the answer            real_top10_ctx  first 8 + top 10% attended prompt tokens + the answer
  real_prefix     the whole cache (context + answer)     real_context    the context only (N5a)

Per arm: exact match, mean F1, mean relayed cache tokens per question (summed over its sub-calls), sub-calls per question and
the rate of sessions that ran out of turns. Relayed tokens come from the logged splice counts for the new arms; for the older
arms they are rebuilt from the trace (cache length = prompt + generated - 1, the last sampled token is not in the cache).
Then paired comparisons on the shared questions: exact McNemar and paired bootstrap CI on exact match, and a paired bootstrap
CI on F1.

Roots: --base_root default ../paper2-fanin (the finished delegation cells), --new_root default . (this worktree).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from lakv.acl_io import log_rows, outcomes  # noqa: E402
from lakv.acl_stats import compare_paired, holm, paired_bootstrap_ci  # noqa: E402

MODELS = {"qwen25": ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
          "mistral": ("mistralai/Mistral-7B-Instruct-v0.3", "Mistral-7B"),
          "qwen3_8b": ("Qwen/Qwen3-8B", "Qwen3-8B")}
LAYOUT = "delegation_v2"
# arm -> (cell template, root key); {m} is the matrix model key
ARM_HOME = {
    "none": ("deleg2_{m}_hotpot", "base"), "real": ("deleg2_{m}_hotpot", "base"),
    "real_prefix": ("deleg2_x4_{m}_hotpot", "base"),
    "real_sinks_only": ("deleg2_c_{m}_hotpot", "new"), "real_top10_ctx": ("deleg2_c_{m}_hotpot", "new"),
    "real_context": ("deleg2_n5a_{m}_hotpot", "new"),
}
# Qwen3-8B's X4 arm lives in its own full delegation cell
HOME_OVERRIDE = {("qwen3_8b", "real_prefix"): ("deleg2_qwen3_8b_hotpot", "base")}


def home(m, arm):
    return HOME_OVERRIDE.get((m, arm), ARM_HOME[arm])


def trace_calls(row):
    return [t for t in (row.get("trace") or []) if t.get("kind") == "child_call"]


def relayed_tokens(arm, row):
    """Cache tokens relayed by the splices of one session, or None when it cannot be told."""
    if arm == "none":
        return 0
    logged = [log["splice"] for log in row.get("audit_logs", []) if isinstance(log, dict) and "splice" in log]
    if logged:
        return sum(s["relayed_tokens"] for s in logged)
    calls = trace_calls(row)
    if arm in ("real", "real_prefix", "real_context") and calls:
        total = 0
        for c in calls:
            plen, answer = len(c["prompt_ids"]), max(len(c["gen_ids"]) - 1, 0)
            total += {"real": answer, "real_prefix": plen + answer, "real_context": plen}[arm]
        return total
    return None


def load_arm(roots, m, arm):
    cell, which = home(m, arm)
    cell = cell.format(m=m)
    root = roots[which]
    o = outcomes(root, cell, arm)
    lg = log_rows(root, MODELS[m][0], LAYOUT, arm)
    return None if o is None or lg is None else (o, lg, cell)


def describe(name, o, lg, arm, qids):
    qs = [q for q in qids if o.get(q) is not None and q in lg]
    em = [o[q] for q in qs]
    f1 = [lg[q]["f1"] for q in qs if lg[q].get("f1") is not None]
    rel = [relayed_tokens(arm, lg[q]) for q in qs]
    rel_ok = [r for r in rel if r is not None]
    calls = [lg[q].get("llm_query_calls", 0) for q in qs]
    out_of_turns = [bool(lg[q].get("hit_max_turns")) for q in qs]
    return (f"{name:<18}{len(qs):>4}  EM {100*np.mean(em):5.1f}%  F1 {100*np.mean(f1):5.1f}%  "
            f"relayed tokens/question {np.mean(rel_ok) if rel_ok else float('nan'):7.1f}  "
            f"sub-calls/question {np.mean(calls):4.2f}  out of turns {100*np.mean(out_of_turns):4.1f}%")


def f1_diff(a, b, qids, seed):
    shared = [q for q in qids if q in a and q in b and a[q].get("f1") is not None and b[q].get("f1") is not None]
    x, y = np.array([a[q]["f1"] for q in shared]), np.array([b[q]["f1"] for q in shared])
    d = x - y
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return len(shared), float(d.mean()), float(lo), float(hi)


def pairs_report(data, pairs, qids, seed, title):
    print(f"\n{title}")
    pvals = {}
    for a, b in pairs:
        if a not in data or b not in data:
            continue
        c = compare_paired(data[a][0], data[b][0], seed=seed, qids=qids)
        if c is None:
            continue
        n, d, lo, hi = f1_diff(data[a][1], data[b][1], qids, seed)
        print(f"  {a} - {b}:")
        print("    EM: " + c.line("A", "B"))
        print(f"    F1: diff {100*d:+5.1f}pp 95%CI [{100*lo:+5.1f},{100*hi:+5.1f}]  n={n}")
        pvals[f"{a} - {b}"] = c.p_mcnemar
    if len(pvals) > 1:
        print("  Holm-adjusted McNemar p over this family: " +
              ", ".join(f"{k}: {v:.4f}" for k, v in holm(pvals).items()))


def analyse_c(args):
    for m in MODELS:
        analyse_c_model(args, m)


def analyse_c_model(args, m):
    roots = {"base": args.base_root, "new": args.new_root}
    arms = ["none", "real", "real_sinks_only", "real_top10_ctx", "real_prefix"]
    data = {}
    for arm in arms:
        got = load_arm(roots, m, arm)
        if got is None:
            print(f"not available yet: {arm} ({home(m, arm)[0].format(m=m)})")
        else:
            data[arm] = got
    if "real_sinks_only" not in data and "real_top10_ctx" not in data:
        return
    qids = sorted(set.intersection(*[set(o) for o, _, _ in data.values()]))
    print("=" * 128)
    print(f"Experiment C: {MODELS[m][1]}, HotpotQA delegation v2, {len(qids)} shared questions")
    print("=" * 128)
    for arm in arms:
        if arm in data:
            print("  " + describe(arm, data[arm][0], data[arm][1], arm, qids))
    pairs_report(data, [("real_sinks_only", "real"), ("real_top10_ctx", "real"), ("real_prefix", "real"),
                        ("real_top10_ctx", "real_sinks_only"), ("real_prefix", "real_top10_ctx"),
                        ("real_sinks_only", "none")], qids, args.seed,
                 "paired comparisons (the first two are the pre-registered primaries: does adding context to the answer help?)")
    print("\nReading guide (pre-registered, R-038): real vs real_prefix says whether the context matters at all; the two new arms say how\n"
          "much of it. A gain from sinks_only would point at attention sinks/anchoring, not information; a gain from top10_ctx but not\n"
          "sinks_only would point at the attended context tokens themselves.")


def analyse_n5a(args):
    roots = {"base": args.base_root, "new": args.new_root}
    family = {}
    for m in MODELS:
        data = {}
        for arm in ("none", "real", "real_prefix", "real_context"):
            got = load_arm(roots, m, arm)
            if got is not None:
                data[arm] = got
        if "real_context" not in data:
            print(f"{MODELS[m][1]}: real_context not available yet")
            continue
        qids = sorted(set.intersection(*[set(o) for o, _, _ in data.values()]))
        print("=" * 128)
        print(f"N5a: {MODELS[m][1]}, HotpotQA delegation v2, {len(qids)} shared questions")
        print("=" * 128)
        for arm in ("none", "real", "real_context", "real_prefix"):
            if arm in data:
                print("  " + describe(arm, data[arm][0], data[arm][1], arm, qids))
        pairs_report(data, [("real_context", "none"), ("real_context", "real"), ("real_prefix", "real_context"),
                            ("real_prefix", "real")], qids, args.seed, "paired comparisons")
        c = compare_paired(data["real_context"][0], data["none"][0], seed=args.seed, qids=qids)
        if c:
            family[MODELS[m][1]] = c.p_mcnemar
        print()
    if len(family) > 1:
        print("primary family (real_context vs none, one test per model), Holm-adjusted: " +
              ", ".join(f"{k}: {v:.4f}" for k, v in holm(family).items()))


def analyse_finished(args):
    """N5a, restricted to sessions that finished (did not run out of turns). Descriptive: finishing is itself affected by the arm,
    so a restricted comparison is selected and is not a causal estimate. Reported with the all-questions number next to it."""
    roots = {"base": args.base_root, "new": args.new_root}
    for m in MODELS:
        data = {}
        for arm in ("none", "real", "real_context", "real_prefix"):
            got = load_arm(roots, m, arm)
            if got is not None:
                data[arm] = got
        if "real_context" not in data:
            continue
        qids = sorted(set.intersection(*[set(o) for o, _, _ in data.values()]))
        fin = {arm: {q for q in qids if not data[arm][1][q].get("hit_max_turns")} for arm in data}
        print("=" * 110)
        print(f"{MODELS[m][1]}: accuracy among FINISHED sessions (no turn-limit hit), {len(qids)} shared questions")
        print("=" * 110)
        print(f"  {'arm':<14}{'finished':>10}{'correct/finished':>20}{'  all-questions EM':>20}")
        for arm in ("none", "real", "real_context", "real_prefix"):
            if arm not in data:
                continue
            o = data[arm][0]
            f = sorted(fin[arm])
            k = sum(o[q] for q in f)
            print(f"  {arm:<14}{len(f):>7}/{len(qids)}{k:>11}/{len(f):<3} {100*k/max(len(f),1):5.1f}%{100*np.mean([o[q] for q in qids]):15.1f}%")
        both = sorted(fin["real_context"] & fin["none"])
        c = compare_paired(data["real_context"][0], data["none"][0], seed=args.seed, qids=both)
        if c:
            print(f"  real_context vs none, questions where BOTH finished (n={len(both)}):")
            print("     " + c.line("real_context", "none"))
        both = sorted(fin["real_context"] & fin["real"])
        c = compare_paired(data["real_context"][0], data["real"][0], seed=args.seed, qids=both)
        if c:
            print(f"  real_context vs real, questions where BOTH finished (n={len(both)}):")
            print("     " + c.line("real_context", "real"))
        lost = sorted(set(qids) - fin["real_context"])
        n_real_ok = sum(data["real"][0][q] for q in lost)
        print(f"  real_context ran out of turns on {len(lost)} questions; `real` answered {n_real_ok} of them correctly "
              f"({100*n_real_ok/max(len(lost),1):.0f}%), `none` {sum(data['none'][0][q] for q in lost)}")
        print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["c", "n5a", "n5a_finished"])
    ap.add_argument("--base_root", default=str(ROOT.parent / "paper2-fanin"))
    ap.add_argument("--new_root", default=str(ROOT))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"c": analyse_c, "n5a": analyse_n5a, "n5a_finished": analyse_finished}[args.what](args)


if __name__ == "__main__":
    main()
