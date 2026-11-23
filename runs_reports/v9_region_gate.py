"""Overnight 9, step 2 gate: 5 questions, both region arms, eager attention.
For every receiving hop: attention mass of the LAST input position on the hidden positions (must be exactly 0
in every layer and head), on the visible positions (reference), and the same hidden positions' mass when NOT
masked (shows the check is not vacuous). Prints hop texts / answers so fluency can be judged by eye.
Run from the matched-donor worktree (needs the venv: source env.sh)."""
import os, sys, json, time
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, ".")
import torch
import run as R
from lakv.evaluator import Evaluator, REGION_CONFIGS
from lakv.pipeline import LAKVPipeline
from lakv.qa_scoring import extract_qa_answer, exact_match_score

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-7B-Instruct"
PROFILE = "profiles/qwen_gsm8k.json"
N = 5
model, tok = R.load_model(MODEL, "cuda", attn_implementation="eager")
data = R.load_dataset_samples("hotpotqa", "validation", n=N)
ev = Evaluator(model, tok, device="cuda")
ev._audit_donor_seed = 0
rows, ok_all = [], True
out_lines = []
for cfg in REGION_CONFIGS:
    pipe, _ = ev._build_pipeline(cfg, PROFILE, arch="legacy", dataset="hotpotqa", greedy=True)
    meas = []

    def wrap(fn_name, is_final):
        orig = getattr(pipe, fn_name)

        def f(input_ids, injected_kv_tuple=None, *a, hidden_positions=None, **k):
            if injected_kv_tuple is not None and hidden_positions is not None:
                L = int(injected_kv_tuple[0][0].shape[2]); P = int(input_ids.shape[1])
                h = hidden_positions.to(input_ids.device)
                for masked in (True, False):
                    cache = LAKVPipeline._to_dynamic_cache(tuple((kk.clone(), vv.clone()) for kk, vv in injected_kv_tuple))
                    m = torch.ones((1, L + P), dtype=torch.long, device=input_ids.device)
                    if masked:
                        m[0, :L][h] = 0
                    pos = torch.arange(L, L + P, device=input_ids.device).unsqueeze(0)
                    with torch.no_grad():
                        o = model(input_ids=input_ids, past_key_values=cache, position_ids=pos, attention_mask=m,
                                  use_cache=True, output_attentions=True)
                    hid_mass, hid_max, vis_mass = [], 0.0, []
                    for l, at in enumerate(o.attentions):
                        row = at[0, :, -1, :L].float()                     # [heads, L]
                        hid_mass.append(float(row[:, h].sum(-1).mean()))
                        hid_max = max(hid_max, float(row[:, h].max()) if h.any() else 0.0)
                        vis_mass.append(float(row[:, ~h].sum(-1).mean()))
                    meas.append({"hop": "final" if is_final else "mid", "cache_len": L, "n_hidden": int(h.sum()),
                                 "masked": masked, "mean_mass_on_hidden": sum(hid_mass) / len(hid_mass),
                                 "max_single_weight_on_hidden": hid_max, "mean_mass_on_visible_cache": sum(vis_mass) / len(vis_mass)})
                    del o, cache
                    torch.cuda.empty_cache()
            return orig(input_ids, injected_kv_tuple, *a, hidden_positions=hidden_positions, **k)
        setattr(pipe, fn_name, f)
    wrap("_generate", True)
    wrap("_generate_intermediate_with_hidden", False)
    correct = 0
    t0 = time.time()
    for i, s in enumerate(data):
        r = pipe.run(s["question"])
        pred = extract_qa_answer(r.answer)
        ok = exact_match_score(pred, s["answer"]) if "answer" in s else None
        correct += bool(ok)
        reg = [l for l in pipe.last_run_audit_logs if l.get("mode") == "region"]
        out_lines.append(f"[{cfg}] q{i} gold={s.get('answer')!r} pred={pred!r} ok={ok} regions={[(l['agent_idx'], l['cache_len'], l['mask_n_hidden'], l['ranges']) for l in reg]}")
        out_lines.append("    hop0: " + (r.hop_texts[0][:220].replace("\n", " ") if r.hop_texts else ""))
        out_lines.append("    hop1: " + (r.hop_texts[1][:220].replace("\n", " ") if len(r.hop_texts) > 1 else ""))
        out_lines.append("    final: " + r.answer[:220].replace("\n", " "))
    out_lines.append(f"== {cfg}: {correct}/{N} correct, {(time.time()-t0)/N:.1f}s/q")
    m_on = [m for m in meas if m["masked"]]; m_off = [m for m in meas if not m["masked"]]
    exact0 = all(m["max_single_weight_on_hidden"] == 0.0 and m["mean_mass_on_hidden"] == 0.0 for m in m_on)
    ok_all &= exact0 and len(m_on) == 2 * N
    out_lines.append(f"== {cfg}: measurements masked={len(m_on)} (expect {2*N}); max weight on hidden positions when masked = "
                     f"{max(m['max_single_weight_on_hidden'] for m in m_on):.3g}; mean mass on hidden when masked = "
                     f"{max(m['mean_mass_on_hidden'] for m in m_on):.3g}; same positions UNMASKED: mean mass "
                     f"{sum(m['mean_mass_on_hidden'] for m in m_off)/len(m_off):.4f}, max weight "
                     f"{max(m['max_single_weight_on_hidden'] for m in m_off):.3g}; EXACTLY ZERO: {exact0}")
    json.dump(meas, open(f"C:/Users/Student5/Projects/LAKV_runs/sendback/s3/v9_region_gate_{cfg}_{MODEL.split('/')[-1]}.json", "w"))
out_lines.append(f"GATE mass==0: {'PASS' if ok_all else 'FAIL'}")
txt = "\n".join(out_lines)
print(txt)
open(f"C:/Users/Student5/Projects/LAKV_runs/sendback/s3/v9_region_gate_{MODEL.split('/')[-1]}.txt", "w", encoding="utf-8").write(txt + "\n")
