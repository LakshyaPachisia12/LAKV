"""Production-kernel (sdpa) check for the region masks: at the Finalizer, logits with the hidden positions
masked (attention_mask=0, true RoPE positions) vs logits with those key/value positions physically deleted
from the cache (same position ids), vs unmasked. Same real model, bf16, 3 questions, both arms."""
import os, sys, json
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, ".")
import torch
import run as R
from lakv.evaluator import Evaluator, REGION_CONFIGS
from lakv.pipeline import LAKVPipeline
MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-7B-Instruct"
model, tok = R.load_model(MODEL, "cuda", attn_implementation="sdpa")
data = R.load_dataset_samples("hotpotqa", "validation", n=3)
ev = Evaluator(model, tok, device="cuda"); ev._audit_donor_seed = 0
lines = []
for cfg in REGION_CONFIGS:
    pipe, _ = ev._build_pipeline(cfg, "profiles/qwen_gsm8k.json", arch="legacy", dataset="hotpotqa", greedy=True)
    orig = pipe._generate
    def f(input_ids, injected_kv_tuple=None, *a, hidden_positions=None, **k):
        if injected_kv_tuple is not None and hidden_positions is not None:
            L = int(injected_kv_tuple[0][0].shape[2]); P = int(input_ids.shape[1]); h = hidden_positions.to(input_ids.device)
            pos = torch.arange(L, L + P, device=input_ids.device).unsqueeze(0)
            def fwd(kv, mask):
                with torch.no_grad():
                    return model(input_ids=input_ids, past_key_values=LAKVPipeline._to_dynamic_cache(kv), position_ids=pos,
                                 attention_mask=mask, use_cache=True).logits[:, -1].float()
            clone = tuple((kk.clone(), vv.clone()) for kk, vv in injected_kv_tuple)
            m = torch.ones((1, L + P), dtype=torch.long, device=input_ids.device); m[0, :L][h] = 0
            a_ = fwd(clone, m)
            keep = ~h
            cut = tuple((kk[:, :, keep].clone(), vv[:, :, keep].clone()) for kk, vv in injected_kv_tuple)
            b_ = fwd(cut, torch.ones((1, int(keep.sum()) + P), dtype=torch.long, device=input_ids.device))
            u_ = fwd(tuple((kk.clone(), vv.clone()) for kk, vv in injected_kv_tuple), torch.ones((1, L + P), dtype=torch.long, device=input_ids.device))
            lines.append(f"[{cfg}] L={L} hidden={int(h.sum())}: max|masked-deleted|={float((a_-b_).abs().max()):.4f}  max|masked-unmasked|={float((a_-u_).abs().max()):.4f}  argmax same(masked,deleted)={int(a_.argmax())==int(b_.argmax())}  argmax same(masked,unmasked)={int(a_.argmax())==int(u_.argmax())}")
        return orig(input_ids, injected_kv_tuple, *a, hidden_positions=hidden_positions, **k)
    pipe._generate = f
    for s in data: pipe.run(s["question"])
txt = "\n".join(lines); print(txt)
open("C:/Users/Student5/Projects/LAKV_runs/sendback/s3/v9_region_sdpa_equiv_%s.txt" % MODEL.split("/")[-1], "w").write(txt + "\n")
