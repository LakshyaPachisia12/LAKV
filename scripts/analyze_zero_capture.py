"""X1/X2 analysis (docs/plans/THESIS_DECISION_DEC7.md, predictions in RESULTS_LOG R-022). CPU only, reads summaries.

  python scripts/analyze_zero_capture.py            # every model with an intact20_logits and a zeroed20 summary

For each model, from results/attention_mass/<model>_hotpotqa_{intact20_logits,zeroed20,intact20}.summary.json:
  layer0_max_abs_diff   max over heads |predicted - measured| attention on zeroed slots at layer 0 (identity check)
  predicted / measured  mean over layers and heads of the attention zeroed slots get (predicted from intact logits)
  intact                mean attention the same slots get with their real content
  ratio                 measured zeroed / intact (the R-022 X2 statistic)
  margin                mean over heads of log Z_kept - log m (> 0: real keys outweigh the zero slots)
  heads_zero_wins       share of heads where the predicted zero capture is above 0.5
  rho_layers            Spearman correlation over layers of predicted vs measured
  rho_sink              Spearman correlation over heads of intact slot-0 (sink) mass vs measured zero capture
"""
import glob
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DIR = os.path.join(ROOT, "results", "attention_mass")
QK_NORM = {"Qwen3-8B": True, "Qwen3-4B": True, "Qwen3-1.7B": True, "OLMo-2-1124-7B-Instruct": True,
           "Qwen2.5-7B-Instruct": False, "Qwen2.5-3B-Instruct": False, "Mistral-7B-Instruct-v0.3": False,
           "Phi-4-mini-instruct": False, "SmolLM3-3B": False, "Falcon3-7B-Instruct": False,
           "granite-3.3-8b-instruct": False, "EXAONE-4.0-1.2B": True, "OLMo-2-0425-1B-Instruct": True,
           "OLMoE-1B-7B-0125-Instruct": True, "Apertus-8B-Instruct-2509": True}
PROSPECTIVE = {"Phi-4-mini-instruct", "SmolLM3-3B", "Falcon3-7B-Instruct", "granite-3.3-8b-instruct",
               "EXAONE-4.0-1.2B", "OLMo-2-0425-1B-Instruct", "OLMoE-1B-7B-0125-Instruct", "Apertus-8B-Instruct-2509"}


def load(path):
    with open(path) as f:
        return json.load(f)


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else float("nan")


def model_row(short):
    logit = load(os.path.join(DIR, f"{short}_hotpotqa_intact20_logits.summary.json"))
    zeroed = load(os.path.join(DIR, f"{short}_hotpotqa_zeroed20.summary.json"))
    pred_lh, meas_lh = logit["predicted_zero_capture_per_layer_head"], zeroed["mass_damaged_per_layer_head"]
    layer0 = max(abs(p - m) for p, m in zip(pred_lh[0], meas_lh[0]))
    flat_pred = [v for layer in pred_lh for v in layer]
    sink = [v for layer in logit["mass_slot0_per_layer_head"] for v in layer]
    meas_flat = [v for layer in meas_lh for v in layer]
    margins = logit["log_z_kept_minus_log_m_per_layer"]
    return {"model": short, "qk_norm": QK_NORM.get(short), "prospective": short in PROSPECTIVE,
            "layer0_max_abs_diff": layer0, "predicted": logit["predicted_zero_capture_mean"],
            "measured": zeroed["mass_damaged_mean"], "intact": logit["mass_damaged_mean"],
            "ratio": zeroed["mass_damaged_mean"] / logit["mass_damaged_mean"],
            "margin": sum(margins) / len(margins),
            "heads_zero_wins": sum(v > 0.5 for v in flat_pred) / len(flat_pred),
            "rho_layers": spearman(logit["predicted_zero_capture_per_layer"], zeroed["mass_damaged_per_layer"]),
            "rho_sink": spearman(sink, meas_flat), "n_layers": len(pred_lh)}


def main():
    shorts = sorted(os.path.basename(p).split("_hotpotqa_")[0]
                    for p in glob.glob(os.path.join(DIR, "*_hotpotqa_intact20_logits.summary.json")))
    rows = []
    for short in shorts:
        if not os.path.exists(os.path.join(DIR, f"{short}_hotpotqa_zeroed20.summary.json")):
            print(f"{short}: no zeroed summary yet")
            continue
        rows.append(model_row(short))
    rows.sort(key=lambda r: -r["ratio"])
    print("| Model | QK-norm | New | L0 max diff | Predicted | Measured | Intact | Zeroed/intact | Margin logZ-logm "
          "| Heads zeros win | rho layers | rho sink |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['model']} | {'yes' if r['qk_norm'] else 'no'} | {'yes' if r['prospective'] else ''} | "
              f"{r['layer0_max_abs_diff']:.1e} | {r['predicted']:.3f} | {r['measured']:.3f} | {r['intact']:.3f} | "
              f"{r['ratio']:.2f}x | {r['margin']:+.2f} | {100 * r['heads_zero_wins']:.0f}% | {r['rho_layers']:.2f} | "
              f"{r['rho_sink']:.2f} |")
    prospective = [r for r in rows if r["prospective"]]
    if prospective:
        hits = sum((r["ratio"] > 1.5) if not r["qk_norm"] else (r["ratio"] < 1.0) for r in prospective)
        print(f"\nX2 pre-registered rule (no QK-norm > 1.5x, QK-norm < 1.0x): {hits} of {len(prospective)} models run "
              "land on the predicted side")
    json.dump(rows, open(os.path.join(DIR, "zero_capture_analysis.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
