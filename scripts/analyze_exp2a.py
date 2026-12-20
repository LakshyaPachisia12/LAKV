"""Experiment 2 part A (RESULTS_LOG R-095): where does a zero key sit among the real keys' logits, and how much attention do the
zeroed slots take? Reads the summaries written by scripts/attention_mass.py; loads no model.

  python scripts/attention_mass.py --model <m> --dataset hotpotqa --condition intact --pct 10 --n 20 --logits
  python scripts/attention_mass.py --model <m> --dataset hotpotqa --condition zeroed --pct 10 --n 20
  python scripts/analyze_exp2a.py [--dir results/attention_mass] [--json results/exp2a_summary.json]
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODELS = {"Qwen2.5-7B": "Qwen2.5-7B-Instruct", "Mistral-7B": "Mistral-7B-Instruct-v0.3", "Qwen3-8B": "Qwen3-8B",
          # R-110 (Modal, scripts/modal_exp2a.py): the three models added so that the table has the zero-key table's six models
          "Llama-3.1-8B": "Llama-3.1-8B-Instruct", "Qwen2.5-14B": "Qwen2.5-14B-Instruct", "OLMo-2-7B": "OLMo-2-1124-7B-Instruct"}
QK_NORM = {"Qwen2.5-7B": False, "Mistral-7B": False, "Qwen3-8B": True, "Llama-3.1-8B": False, "Qwen2.5-14B": False,
           "OLMo-2-7B": True}
PRE_REGISTERED = ("Qwen2.5-7B", "Mistral-7B", "Qwen3-8B")   # R-095: P1 and P2 were registered on these three only
ORDER_PREDICTION = ("Mistral-7B", "Qwen2.5-7B", "Qwen3-8B")        # pre-registered, most to least zero capture
RHO_THRESHOLD = 0.5


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for t in range(i, j + 1):
            out[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va, vb = sum((x - ma) ** 2 for x in ra), sum((y - mb) ** 2 for y in rb)
    return cov / math.sqrt(va * vb) if va > 0 and vb > 0 else float("nan")


def load(directory: Path, stem: str, condition: str, pct: int, logits: bool):
    path = directory / f"{stem}_hotpotqa_{condition}{pct}{'_logits' if logits else ''}.summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def model_row(intact: dict, zeroed: dict) -> dict:
    heads_zero_win = []
    pred_head = intact["predicted_zero_capture_per_layer_head"]
    real_head = intact["mass_damaged_per_layer_head"]
    for pl, rl in zip(pred_head, real_head):
        heads_zero_win.extend(p > r for p, r in zip(pl, rl))
    quant = intact["kept_logit_quantiles_per_layer"]
    q_index = intact["kept_logit_quantiles"].index(0.5)
    return {"n": intact["n_questions"],
            "intact_mass": intact["mass_damaged_mean"], "zeroed_mass": zeroed["mass_damaged_mean"],
            "ratio": zeroed["mass_damaged_mean"] / intact["mass_damaged_mean"],
            "predicted_mass": intact["predicted_zero_capture_mean"],
            "heads_zero_wins": sum(heads_zero_win) / len(heads_zero_win),
            "frac_real_logits_below_zero": sum(intact["frac_below_zero_kept_per_layer"]) / len(intact["frac_below_zero_kept_per_layer"]),
            "median_real_logit": sum(q[q_index] for q in quant) / len(quant),
            "zeroed_mass_per_layer": zeroed["mass_damaged_per_layer"],
            "intact_mass_per_layer": intact["mass_damaged_per_layer"],
            "frac_below_zero_per_layer": intact["frac_below_zero_kept_per_layer"],
            "damaged_fraction_of_keys": zeroed["damaged_fraction_of_keys_mean"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "results" / "attention_mass"))
    ap.add_argument("--pct", type=int, default=10)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    directory = Path(args.dir)
    rows = {}
    for name, stem in MODELS.items():
        intact = load(directory, stem, "intact", args.pct, True)
        zeroed = load(directory, stem, "zeroed", args.pct, False)
        if intact is None or zeroed is None:
            print(f"{name}: missing {'intact+logits' if intact is None else ''} {'zeroed' if zeroed is None else ''}")
            continue
        if "frac_below_zero_kept_per_layer" not in intact:
            print(f"{name}: the intact summary predates the logit distribution (rerun with the novelty-wave attention_mass.py)")
            continue
        rows[name] = model_row(intact, zeroed)
    if not rows:
        return 1
    print(f"\nZero-filled last {args.pct}% of the sender cache; the receiver's last prompt token, mean over questions, layers, heads.\n")
    print(f"{'model':<12}{'QKn':<5}{'n':>3} {'intact':>7} {'zeroed':>7} {'ratio':>6} {'predict':>8} {'zeros win':>10} "
          f"{'real<0':>7} {'median real logit':>18}")
    for name, r in rows.items():
        print(f"{name:<12}{'yes' if QK_NORM[name] else 'no':<5}{r['n']:>3} {r['intact_mass']:7.3f} {r['zeroed_mass']:7.3f} "
              f"{r['ratio']:6.2f} {r['predicted_mass']:8.3f} {100 * r['heads_zero_wins']:9.0f}% "
              f"{100 * r['frac_real_logits_below_zero']:6.1f}% {r['median_real_logit']:18.2f}")
    present = [m for m in ORDER_PREDICTION if m in rows]
    ordered = all(rows[a]["zeroed_mass"] > rows[b]["zeroed_mass"] for a, b in zip(present, present[1:]))
    print(f"\nP1 order of zeroed mass {' > '.join(ORDER_PREDICTION)}: {'MET' if ordered and len(present) == 3 else 'NOT MET or incomplete'}")
    per_model_rho = {name: spearman(r["frac_below_zero_per_layer"], r["zeroed_mass_per_layer"]) for name, r in rows.items()}

    def pooled(names):
        x, y = [], []
        for name in names:
            x += rows[name]["frac_below_zero_per_layer"]
            y += rows[name]["zeroed_mass_per_layer"]
        return spearman(x, y)

    registered = [m for m in PRE_REGISTERED if m in rows] or list(rows)
    rho = pooled(registered)
    print(f"P2 Spearman over (model, layer), share of real logits below 0 vs measured zeroed mass, pre-registered models "
          f"({', '.join(registered)}): {rho:+.2f} "
          f"(per model {', '.join(f'{m} {v:+.2f}' for m, v in per_model_rho.items())}) -> "
          f"{'MET' if rho > RHO_THRESHOLD else 'NOT MET'} (threshold {RHO_THRESHOLD})")
    rho_all = pooled(list(rows))
    if len(rows) > len(registered):
        print(f"P2 extended to all {len(rows)} models (exploratory, not pre-registered): {rho_all:+.2f}")
    for name, r in rows.items():
        top = sorted(range(len(r["zeroed_mass_per_layer"])), key=lambda i: -r["zeroed_mass_per_layer"][i])[:3]
        print(f"  {name}: layers with the most zero capture {top} "
              f"({', '.join(f'{r['zeroed_mass_per_layer'][i]:.2f}' for i in top)}); layer 0: {r['zeroed_mass_per_layer'][0]:.3f}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"rows": rows, "P1": bool(ordered and len(present) == 3), "rho": rho,
                                               "rho_all_models": rho_all, "per_model_rho": per_model_rho}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
