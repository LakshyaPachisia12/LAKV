"""Experiment 1 (RESULTS_LOG R-094): analysis of the K >= 3 fan-in decomposition. Reads finished x1_* cells; loads no model.

  python scripts/analyze_exp1.py [--root <worktree>] [--json results/exp1_summary.json]

Per model and K it reports accuracy of every arm, the replay/joint-path GATES, and the exact additive decomposition of
text_ids - right_aligned along two paths (the decomposition is path-dependent; see lakv/fanin_joint.py):

  X (context first)    text_ids - joint_sink4 | joint_sink4 - joint_concat | joint_concat - joint_ra | joint_ra - right_aligned
                       cross-child context    shared vs per-child sinks    positions (negative: RA is better)   gate (~0)
  Y (positions first)  text_ids - joint_ra_ctx | joint_ra_ctx - joint_ra | joint_ra - right_aligned
                       positions, with context  context under RA positions   gate (~0)

and arm B (hiding the later children's first 1 / 4 slots from the aggregator, on the right-aligned cache merge).
The pre-registered reading rules are in RESULTS_LOG R-094; classify() implements them.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lakv.acl_io import log_path, outcomes, read_jsonl  # noqa: E402
from lakv.acl_stats import compare_paired, holm  # noqa: E402

MODELS = {"qwen25": "Qwen/Qwen2.5-7B-Instruct", "qwen3_8b": "Qwen/Qwen3-8B"}
KS = (2, 3, 4)
STEPS = (("context", "fanin_text_ids", "fanin_joint_sink4"),
         ("sink_sharing", "fanin_joint_sink4", "fanin_joint_concat"),
         ("positions", "fanin_joint_concat", "fanin_joint_ra"),
         ("joint_vs_rebuilt", "fanin_joint_ra", "merge_right_aligned"))
STEPS_Y = (("positions_with_context", "fanin_text_ids", "fanin_joint_ra_ctx"),
           ("context_under_ra", "fanin_joint_ra_ctx", "fanin_joint_ra"),
           ("joint_vs_rebuilt", "fanin_joint_ra", "merge_right_aligned"))
GATE_TOKEN_AGREEMENT = 0.97      # pre-registered: share of questions whose aggregator tokens are identical
CONTEXT_SHARE, SINK_SHARE, MIN_GAP = 0.60, 0.50, 0.05


def cell_id(model: str, k: int) -> str:
    return f"x1_{model}_k{k}_n200"


def decompose(arms: Dict[str, Dict[int, Optional[int]]]) -> dict:
    """The exact additive decomposition from per-question outcomes {arm: {qid: 0/1/None}}. Steps are accuracy points
    (proportions) on the questions scored in ALL five arms, so they sum to `total` exactly."""
    needed = ["fanin_text_ids", "fanin_joint_sink4", "fanin_joint_concat", "fanin_joint_ra", "fanin_joint_ra_ctx",
              "merge_right_aligned"]
    shared = set.intersection(*[{q for q, v in arms[a].items() if v is not None} for a in needed])
    out = {"n": len(shared), "steps": {}}
    total = compare_paired(arms["fanin_text_ids"], arms["merge_right_aligned"], qids=shared)
    out["total"] = total
    for name, hi, lo in STEPS:
        out["steps"][name] = compare_paired(arms[hi], arms[lo], qids=shared)
    out["sum_of_steps"] = sum(c.diff for c in out["steps"].values()) if shared else float("nan")
    out["steps_y"] = {name: compare_paired(arms[hi], arms[lo], qids=shared) for name, hi, lo in STEPS_Y}
    out["sum_of_steps_y"] = sum(c.diff for c in out["steps_y"].values()) if shared else float("nan")
    return out


def classify(dec: dict, nosink4: Optional[object]) -> str:
    """The pre-registered reading at K = 4 for one model (R-094): context-bound / sink-bound / mixed / gap not reproduced.

    context-bound needs the context step to carry at least 60% of the gap, with a 95% CI above 0, on BOTH decomposition
    paths (X: text_ids - joint_sink4; Y: joint_ra_ctx - joint_ra), because the split of a gap among factors depends on
    the order they are taken in. sink-bound: hiding the later children's first 4 slots recovers at least half the gap."""
    total = dec["total"]
    if total is None or total.diff < MIN_GAP or total.ci95[0] <= 0:
        return "gap not reproduced"
    ctx, ctx_y = dec["steps"]["context"], dec["steps_y"]["context_under_ra"]
    context_bound = all(c.diff >= CONTEXT_SHARE * total.diff and c.ci95[0] > 0 for c in (ctx, ctx_y))
    sink_bound = nosink4 is not None and nosink4.diff >= SINK_SHARE * total.diff and nosink4.ci95[0] > 0
    if context_bound and not sink_bound:
        return "context-bound"
    if sink_bound and not context_bound:
        return "sink-bound"
    return "mixed"


def token_agreement(root: Path, model_name: str, k: int, arm_a: str, arm_b: str) -> Optional[dict]:
    """Share of questions whose aggregator generated tokens are identical in two arms (from the per-question logs)."""
    def agg(arm):
        path = log_path(root, model_name, "fanin", arm, n_children=k)
        rows = read_jsonl(path)
        return None if rows is None else {r["qid"]: r["agents"][-1]["gen_ids"] for r in rows
                                         if r.get("skip_reason") is None and r.get("agents")}
    a, b = agg(arm_a), agg(arm_b)
    if a is None or b is None:
        return None
    shared = sorted(set(a) & set(b))
    same = sum(a[q] == b[q] for q in shared)
    return {"n": len(shared), "identical": same, "rate": same / len(shared) if shared else float("nan")}


def real_outcomes(root: Path, model_name: str, k: int) -> Optional[Dict[int, Optional[int]]]:
    rows = read_jsonl(log_path(root, model_name, "fanin", "real", n_children=k))
    if rows is None:
        return None
    last = {r["qid"]: r for r in rows}          # the last row of a qid wins, as in read_log
    return {q: (None if r.get("skip_reason") is not None else r.get("score")) for q, r in last.items()}


def fmt(c) -> str:
    return "n/a" if c is None else c.line("", "").replace("  vs  ", " vs ")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    root = Path(args.root)
    summary = {}
    for model, model_name in MODELS.items():
        for k in KS:
            cid = cell_id(model, k)
            names = ["merge_concat", "merge_right_aligned", "merge_right_aligned_nosink1", "merge_right_aligned_nosink4",
                     "fanin_text_ids", "fanin_joint_concat", "fanin_joint_ra", "fanin_joint_sink4", "fanin_joint_ra_nosink4",
                     "fanin_joint_ctx", "fanin_joint_ra_ctx"]
            arms = {a: outcomes(root, cid, a) for a in names}
            missing = [a for a, v in arms.items() if v is None]
            print(f"\n== {model} K={k} ({cid})")
            if missing:
                print(f"  missing arms: {missing}")
                continue
            real = real_outcomes(root, model_name, k)
            qids = sorted(set(real) & set(arms["merge_concat"])) if real else []
            entry = {"accuracy": {a: sum(bool(v) for q, v in arms[a].items() if v is not None) /
                                  max(1, sum(v is not None for v in arms[a].values())) for a in names}}
            for a in names:
                scored = [v for v in arms[a].values() if v is not None]
                print(f"  {a:<30} {100*entry['accuracy'][a]:5.1f}%  ({len(scored)} scored)")
            # gates
            g1 = sum(real[q] != arms["merge_concat"][q] for q in qids) if real else None
            t1 = token_agreement(root, model_name, k, "fanin_joint_concat", "merge_concat")
            t2 = token_agreement(root, model_name, k, "fanin_joint_ra", "merge_right_aligned")
            t3 = token_agreement(root, model_name, k, "fanin_joint_ra_nosink4", "merge_right_aligned_nosink4")
            t4 = token_agreement(root, model_name, k, "fanin_joint_ctx", "fanin_text_ids")
            gates = {"merge_concat_equals_real_differing": g1, "joint_concat_vs_merge_concat": t1,
                     "joint_ra_vs_merge_right_aligned": t2, "joint_ra_nosink4_vs_merge_ra_nosink4": t3,
                     "joint_ctx_vs_text_ids": t4}
            ok = (g1 == 0 and all(t and t["rate"] >= GATE_TOKEN_AGREEMENT for t in (t1, t2, t3, t4)))
            print(f"  GATES merge_concat==real: {g1} differing | joint_concat tokens == merge_concat: "
                  f"{t1 and round(t1['rate'], 3)} | joint_ra == merge_ra: {t2 and round(t2['rate'], 3)} | "
                  f"joint_ctx == text_ids: {t4 and round(t4['rate'], 3)} | "
                  f"nosink4 routes: {t3 and round(t3['rate'], 3)}  -> {'PASS' if ok else 'FAIL (do not read the decomposition)'}")
            dec = decompose(arms)
            print(f"  total gap  {fmt(dec['total'])}")
            for name, c in dec["steps"].items():
                share = "" if dec["total"].diff == 0 else f"  share {100 * c.diff / dec['total'].diff:5.0f}%"
                print(f"    {name:<18} {fmt(c)}{share}")
            print(f"  path X steps sum {100*dec['sum_of_steps']:+.1f}pp vs total {100*dec['total'].diff:+.1f}pp")
            for name, c in dec["steps_y"].items():
                share = "" if dec["total"].diff == 0 else f"  share {100 * c.diff / dec['total'].diff:5.0f}%"
                print(f"    Y {name:<24} {fmt(c)}{share}")
            print(f"  path Y steps sum {100*dec['sum_of_steps_y']:+.1f}pp vs total {100*dec['total'].diff:+.1f}pp")
            armb = {}
            for h in (1, 4):
                armb[h] = compare_paired(arms[f"merge_right_aligned_nosink{h}"], arms["merge_right_aligned"])
                print(f"  arm B  nosink{h} - right_aligned  {fmt(armb[h])}")
            verdict = classify(dec, armb[4]) if k == 4 else None
            if verdict:
                print(f"  READING (K=4, pre-registered): {verdict}")
            entry.update(gates_pass=bool(ok), gates={k_: v for k_, v in gates.items()},
                         total=dec["total"].diff, steps={n: c.diff for n, c in dec["steps"].items()},
                         step_p={n: c.p_mcnemar for n, c in dec["steps"].items()},
                         steps_y={n: c.diff for n, c in dec["steps_y"].items()},
                         step_y_p={n: c.p_mcnemar for n, c in dec["steps_y"].items()}, verdict=verdict)
            summary[f"{model}_k{k}"] = entry
    # Holm over the primary family: the K=4 context step, per model
    fam = {f"{m}/{path}": summary[f"{m}_k4"][key]["context" if path == "X" else "context_under_ra"]
           for m in MODELS if f"{m}_k4" in summary for path, key in (("X", "step_p"), ("Y", "step_y_p"))}
    if fam:
        print("\nHolm over the K=4 context steps (primary family: 2 models x 2 paths):",
              {k_: round(p, 5) for k_, p in holm(fam).items()})
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
