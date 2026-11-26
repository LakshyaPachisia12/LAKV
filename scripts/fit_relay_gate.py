"""Item-level relay gate: cross-validated evaluation + pre-registered kill criterion.

For each results file (one per model), pairs a RELAY run with an OFF run of
the same items:
  relay: <cfg>__rw1   dual-stream decode at w=1 (ordinary relay answer, plus
                      per-step relay-vs-off divergence features)
  off:   <cfg>__rw0   dual-stream decode at w=0 (the all-layers-masked, i.e.
                      no-relay, answer at the same positions, plus features
                      along that trajectory)
and asks: can a gate fit on features choose, per item, the better of the two
answers, beating the best FIXED policy (always relay / always off)?

Kill criterion (pre-registered, RESEARCH_LOG 2026-11-25 / DELIVERABLE_1):
gain >= 3 points over the best fixed policy, 95% CI excluding 0, on >= 2 of
3 models. CV: 5 folds; the fixed baseline is chosen in hindsight on all data
(conservative for the gate).

Usage:
  python scripts/fit_relay_gate.py results/gate/qwen25/run_X/experiment_results.json \
      results/gate/mistral/run_Y/experiment_results.json ... \
      --relay C_mask__rw1 --off C_mask__rw0 [--features small|all] [--out gate_report.json]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lakv.relay_gate import STEP_FEATURES, evaluate_policies, passes_kill_criterion  # noqa: E402

SMALL = ["jsd_first", "jsd_mean", "jsd_max", "agree_mean",
         "p1_relay_mean", "p1_off_mean", "ent_relay_mean", "ent_off_mean"]


def _features(sample, names):
    ds = sample.get("dual_stream")
    if ds is None:
        raise ValueError(f"idx {sample['idx']}: no dual_stream record (run the config with a __rw<w> suffix)")
    f = ds["features"]
    return [float(f.get(n, np.nan)) for n in names]


def analyse(path, relay_cfg, off_cfg, feature_set, folds, seed):
    d = json.load(open(path))
    for c in (relay_cfg, off_cfg):
        if c not in d:
            raise SystemExit(f"{path}: config {c!r} not found (have {sorted(d)})")
    R = {s["idx"]: s for s in d[relay_cfg]["per_sample"]}
    O = {s["idx"]: s for s in d[off_cfg]["per_sample"]}
    idx = sorted(set(R) & set(O))
    for i in idx:
        if R[i]["question"] != O[i]["question"]:
            raise SystemExit(f"{path}: idx {i} question differs between configs")
    if feature_set == "small":
        names = list(SMALL)
    else:
        names = [f"{f}_{a}" for f in STEP_FEATURES for a in ("first", "mean", "max")] + ["n_steps"]
    X = np.array([_features(R[i], names) + _features(O[i], names) for i in idx], float)
    names_all = [f"relay:{n}" for n in names] + [f"off:{n}" for n in names]
    y_relay = np.array([float(R[i]["correct"]) for i in idx])
    y_off = np.array([float(O[i]["correct"]) for i in idx])
    res = evaluate_policies(X, names_all, y_relay, y_off, n_folds=folds, seed=seed)
    res["file"] = str(path)
    res["relay_cfg"], res["off_cfg"] = relay_cfg, off_cfg
    res["n_relay_only_correct"] = int(((y_relay == 1) & (y_off == 0)).sum())
    res["n_off_only_correct"] = int(((y_relay == 0) & (y_off == 1)).sum())
    res["passes_logistic"] = passes_kill_criterion(res, "logistic")
    res["passes_threshold"] = passes_kill_criterion(res, "threshold")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--relay", default="C_mask__rw1")
    ap.add_argument("--off", default="C_mask__rw0")
    ap.add_argument("--features", choices=["small", "all"], default="small")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    results = [analyse(f, a.relay, a.off, a.features, a.folds, a.seed) for f in a.files]
    for r in results:
        print(f"\n== {r['file']}  (n={r['n']}, relay-only correct {r['n_relay_only_correct']}, "
              f"off-only correct {r['n_off_only_correct']})")
        print(f"   always relay {r['acc_always_relay']:.3f} | always off {r['acc_always_off']:.3f} | "
              f"oracle {r['acc_oracle']:.3f} | best fixed = {r['best_fixed']}")
        for g in ("logistic", "threshold"):
            lo, hi = r[f"delta_{g}_ci95"]
            print(f"   gate[{g:9}] acc {r[f'acc_gate_{g}']:.3f}  relay used {r[f'frac_relay_{g}']:.2f}  "
                  f"delta vs best fixed {r[f'delta_{g}_vs_best_fixed']:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
                  f"passes: {r[f'passes_{g}']}")
        print(f"   threshold rule picked per fold: {r['threshold_features_picked']}")
    for g in ("logistic", "threshold"):
        k = sum(r[f"passes_{g}"] for r in results)
        print(f"\nKill criterion [{g}]: passes on {k}/{len(results)} model(s); "
              f"needs >= 2 of 3 -> {'MET' if k >= 2 else 'NOT MET'}")
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=2))
        print(f"\nwritten {a.out}")


if __name__ == "__main__":
    main()
