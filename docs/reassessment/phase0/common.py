import os  # paths are relative to this file (docs/reassessment/phase0/)
import json, glob, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
# bytes per token per transmitted layer, bf16, K+V
BPT_LAYER = {28: 2*4*128*2, 32: 2*8*128*2, 36: 2*8*128*2}
MODEL_BY_LAYERS = {28: "Qwen2.5-7B", 32: "Mistral-7B", 36: "Qwen3-8B"}

def load_run(run):
    d = json.load(open(os.path.join(ROOT, "results", run, "experiment_results.json")))
    return d.get("results", d)

def hop_len(h):
    b = round(h["original_mb"] * 1e6)
    per = BPT_LAYER[h["n_layers_total"]] * h["n_layers_transmitted"]
    L, r = divmod(b, per)
    assert r == 0, (b, per)
    return L

def model_of(ps):
    return MODEL_BY_LAYERS[ps[0]["hop_stats"][0]["n_layers_total"]]

def all_runs():
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "run_*", "experiment_results.json"))):
        run = os.path.basename(os.path.dirname(f))
        try:
            R = load_run(run)
        except Exception:
            continue
        if not isinstance(R, dict):
            continue
        for cfg, v in R.items():
            if isinstance(v, dict) and v.get("per_sample") and "idx" in v["per_sample"][0]:
                out.append((run, cfg, v["per_sample"]))
    return out
