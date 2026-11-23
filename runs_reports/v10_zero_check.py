"""Overnight 10 step 1: was the pad/fill operator really applied, and does the receiver attend to the zeroed positions?
5 questions, hidden setting (A_nopass), arms real_pad10 and real_fill15 (UNMASKED). Generation runs with sdpa exactly as
in the experiments; the attention-mass measurement is a separate forward on a clone of the injected cache with the model
switched to eager attention for that call only. 'First generated token' = the logits at the last input position of the
receiving hop (the position that emits the first generated token), mean over heads, mass summed over the zeroed positions.
usage: python v10_zero_check.py <model> <profile>   (run from the matched-donor worktree)"""
import os, sys, json
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, ".")
import torch
import run as R
from lakv.evaluator import Evaluator
from lakv.pipeline import LAKVPipeline

MODEL, PROFILE = sys.argv[1], sys.argv[2]
tag = MODEL.split("/")[-1]
model, tok = R.load_model(MODEL, "cuda", attn_implementation="sdpa")
data = R.load_dataset_samples("hotpotqa", "validation", n=5)
nl = model.config.num_hidden_layers
g = nl // 4
groups = [(a * g, (a + 1) * g if a < 3 else nl) for a in range(4)]
ev = Evaluator(model, tok, device="cuda"); ev._audit_donor_seed = 0
rows, out = [], []
for cfg in ("A_nopass_audit_real_pad10", "A_nopass_audit_real_fill15"):
    pipe, _ = ev._build_pipeline(cfg, PROFILE, arch="legacy", dataset="hotpotqa", greedy=True)
    state = {"q": -1}

    def wrap(name):
        orig = getattr(pipe, name)

        def f(input_ids, injected_kv_tuple=None, *a, **k):
            if injected_kv_tuple is not None:
                log = pipe.last_run_audit_logs[-1]
                L = int(injected_kv_tuple[0][0].shape[2]); P = int(input_ids.shape[1])
                s, e = int(log["modified_start"]), int(log["modified_end"])
                if cfg.endswith("pad10"):
                    s, e = int(log["length_before"]), int(log["length_after"])
                K0 = [kv[0][0, :, s:e] for kv in injected_kv_tuple]; V0 = [kv[1][0, :, s:e] for kv in injected_kv_tuple]
                maxK = max(float(x.abs().max()) for x in K0); maxV = max(float(x.abs().max()) for x in V0)
                # positions that are all-zero in every layer's K and V (what the model actually sees as zero)
                allzero = torch.ones(L, dtype=torch.bool, device=injected_kv_tuple[0][0].device)
                for kk, vv in injected_kv_tuple:
                    allzero &= (kk[0].abs().sum(dim=(0, 2)) == 0) & (vv[0].abs().sum(dim=(0, 2)) == 0)
                zi = torch.nonzero(allzero).flatten()
                in_range = bool(((zi >= s) & (zi < e)).all()) if len(zi) else False
                full = bool(allzero[s:e].all())
                model.set_attn_implementation("eager")
                try:
                    cache = LAKVPipeline._to_dynamic_cache(tuple((kk.clone(), vv.clone()) for kk, vv in injected_kv_tuple))
                    pos = torch.arange(L, L + P, device=input_ids.device).unsqueeze(0)
                    with torch.no_grad():
                        o = model(input_ids=input_ids, past_key_values=cache, position_ids=pos,
                                  attention_mask=torch.ones((1, L + P), dtype=torch.long, device=input_ids.device),
                                  use_cache=True, output_attentions=True)
                    zmask = torch.zeros(L, dtype=torch.bool, device=input_ids.device); zmask[s:e] = True
                    mass = [float(at[0, :, -1, :L].float()[:, zmask].sum(-1).mean()) for at in o.attentions]
                    mass_az = [float(at[0, :, -1, :L].float()[:, allzero].sum(-1).mean()) for at in o.attentions]
                    unif = (e - s) / (L + P)
                    del o, cache
                finally:
                    model.set_attn_implementation("sdpa")
                torch.cuda.empty_cache()
                rows.append({"arm": cfg.split("_audit_real_")[1], "q": state["q"], "hop": int(log["agent_idx"]),
                             "len_before": int(log["length_before"]), "len_after": int(log["length_after"]),
                             "inj_len": L, "zero_range": [s, e], "n_zero": e - s,
                             "max_abs_K": maxK, "max_abs_V": maxV, "allzero_positions_found": len(zi),
                             "allzero_all_inside_range": in_range, "range_fully_allzero": full,
                             "mass_by_group": [sum(mass[a:b]) / (b - a) for a, b in groups],
                             "mass_all": sum(mass) / nl, "n_allzero": int(allzero.sum()), "mass_allzero_by_group": [sum(mass_az[a:b]) / (b - a) for a, b in groups], "mass_allzero_all": sum(mass_az) / nl, "uniform_share_allzero": int(allzero.sum()) / (L + P), "uniform_share": unif})
            return orig(input_ids, injected_kv_tuple, *a, **k)
        setattr(pipe, name, f)
    wrap("_generate"); wrap("_generate_intermediate_with_hidden")
    for i, s in enumerate(data):
        state["q"] = i
        r = pipe.run(s["question"])
        out.append(f"[{cfg}] q{i} gold={s['answer']!r} final={r.answer[:80]!r}")
json.dump(rows, open(f"C:/Users/Student5/Projects/LAKV_runs/sendback/s3/v10_zero_check_{tag}.json", "w"))
hdr = ["arm", "q", "hop", "len before", "len after", "zeroed range", "max|K|", "max|V|", "range all-zero", "other zero pos"] + [f"mass L{a}-{b-1}" for a, b in groups] + ["mass all", "uniform share", "n all-zero pos (carried+new)"] + [f"allzero mass L{a}-{b-1}" for a, b in groups] + ["allzero mass all", "allzero uniform share"]
lines = [" | ".join(hdr)]
for r in rows:
    other = r["allzero_positions_found"] - r["n_zero"] if r["allzero_all_inside_range"] else "found outside range"
    lines.append(" | ".join(str(x) for x in [r["arm"], r["q"], r["hop"], r["len_before"], r["len_after"], f"[{r['zero_range'][0]},{r['zero_range'][1]})",
                 r["max_abs_K"], r["max_abs_V"], r["range_fully_allzero"], other] + [f"{m:.3f}" for m in r["mass_by_group"]] + [f"{r['mass_all']:.3f}", f"{r['uniform_share']:.3f}", r["n_allzero"]] + [f"{m:.3f}" for m in r["mass_allzero_by_group"]] + [f"{r['mass_allzero_all']:.3f}", f"{r['uniform_share_allzero']:.3f}"]))
txt = "\n".join(lines + out)
print(txt)
open(f"C:/Users/Student5/Projects/LAKV_runs/sendback/s3/v10_zero_check_{tag}.txt", "w", encoding="utf-8").write(txt + "\n")
