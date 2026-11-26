"""N4: how much attention do zero-filled relay slots soak up, per model?

Hypothesis under test (R-007, untested): zero-fill hurts Mistral (+27 pts
recovered by masking) and Qwen2.5 (+19) but not Qwen3 (-2) because a zero
key gets logit 0, which still enters the softmax ("zero-key dilution"), and
how much mass logit-0 slots take depends on how far real logits sit above 0.
Qwen3 has QK-norm; the others do not.

Input: an experiment_results.json from
  run.py ... --configs A C C_mask --measure_cache_reliance
For every item, `cache_attn_mass_per_layer` is the fraction of the Finalizer's
attention (answer tokens as queries, mean over heads) on relayed-cache slots.
Dropped layers are read from C_mask's hop_logs (`span_masked_layers`).

Reports, for dropped and kept layers separately:
  A       real relayed keys
  C       zero-filled keys in the dropped layers  <- the quantity of interest
  C_mask  masked (must be exactly 0 in dropped layers: a sanity check)
plus the mass a slot "should" get if attention were uniform over keys
(cache_len / total keys), to read the numbers against.

Descriptive only: attention mass is not causal use (lakv/cache_reliance.py).
The causal side is R-004..R-006 (masking vs zero-fill accuracy).

Usage: python scripts/zero_slot_attention.py <experiment_results.json> [...]
"""

import json
import sys
from pathlib import Path

import numpy as np


def dropped_layers(d):
    if "C_mask" not in d:
        raise SystemExit("needs C_mask in the same run (to read the dropped layers)")
    for s in d["C_mask"]["per_sample"]:
        for h in s.get("hop_logs") or []:
            if h.get("span_masked_layers"):
                return sorted(h["span_masked_layers"])
    raise SystemExit("C_mask hop_logs carry no span_masked_layers")


def per_layer(d, cfg):
    rows, uni = [], []
    for s in d[cfg]["per_sample"]:
        m = s.get("cache_attn_mass_per_layer")
        if m is None:
            continue
        rows.append(m)
        cl, pl = s.get("cache_len"), s.get("receiver_prompt_len")
        if cl and pl:
            uni.append(cl / (cl + pl))   # approx. (answer tokens add a few keys)
    if not rows:
        raise SystemExit(f"{cfg}: no cache_attn_mass_per_layer (run with --measure_cache_reliance)")
    return np.array(rows, float), (float(np.mean(uni)) if uni else float("nan"))


def main(paths):
    for p in paths:
        d = json.load(open(p))
        L = dropped_layers(d)
        print(f"\n== {p}\n   dropped layers: {L}")
        out = {}
        for cfg in ("A", "C", "C_mask"):
            if cfg not in d:
                continue
            M, uniform = per_layer(d, cfg)
            n_layers = M.shape[1]
            kept = [i for i in range(n_layers) if i not in L]
            out[cfg] = (M[:, L].mean(1), M[:, kept].mean(1))
            print(f"   {cfg:7} n={M.shape[0]:3}  mass on relay  dropped layers {M[:, L].mean():.3f} "
                  f"(per-item sd {M[:, L].mean(1).std():.3f})  kept layers {M[:, kept].mean():.3f}  "
                  f"| uniform-attention share {uniform:.3f}")
        if "C_mask" in out:
            mx = float(np.abs(out["C_mask"][0]).max())
            print(f"   sanity: C_mask max mass on relay in dropped layers = {mx:.2e} "
                  f"({'OK' if mx < 1e-4 else 'NOT ZERO: check the mask'})")
        if "A" in out and "C" in out:
            dz = out["C"][0] - out["A"][0]
            print(f"   zero-fill minus real, dropped layers: {dz.mean():+.3f} "
                  f"[{np.percentile(dz, 2.5):+.3f}, {np.percentile(dz, 97.5):+.3f}] (item 2.5-97.5 pct)")
        print("   per dropped layer (A real / C zero-filled):")
        if "A" in d and "C" in d:
            MA, _ = per_layer(d, "A")
            MC, _ = per_layer(d, "C")
            print("     " + "  ".join(f"L{l}:{MA[:, l].mean():.2f}/{MC[:, l].mean():.2f}" for l in L))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
