"""Live check: at each receiver prefill, does position_ids start at the injected cache length?
Run from the matched-donor worktree. Uses forward pre-hooks only; no source edits."""
import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, ".")
import torch
from run import load_model, load_dataset_samples
from lakv.evaluator import Evaluator

model, tok = load_model("Qwen/Qwen2.5-7B-Instruct", "cuda")
samples = load_dataset_samples("hotpotqa", "validation", n=1)
ev = Evaluator(model, tok, device="cuda")
calls = []


def hook(mod, args, kwargs):
    ids = kwargs.get("input_ids")
    if ids is None and args:
        ids = args[0]
    pkv = kwargs.get("past_key_values")
    pos = kwargs.get("position_ids")
    if ids is not None and ids.shape[1] > 1 and pkv is not None and pos is not None:
        try:
            clen = pkv.get_seq_length()
        except Exception:
            clen = None
        calls.append((int(ids.shape[1]), clen, int(pos[0, 0]), int(pos[0, -1])))


h = model.register_forward_pre_hook(hook, with_kwargs=True)
for cfg in ("A_nopass_audit_real_pad25", "A_nopass_audit_real_trunc25", "A_nopass_audit_real_fill25"):
    calls.clear()
    pipe, _ = ev._build_pipeline(cfg, "profiles/qwen_gsm8k.json", arch="legacy", dataset="hotpotqa", greedy=True)
    r = pipe.run(samples[0]["question"])
    logs = [l for l in pipe.last_run_audit_logs if "length_after" in l]
    print(cfg)
    for l in logs:
        print("  audit hop", l["agent_idx"], "length_after", l["length_after"])
    for c in calls:
        print("  prefill: prompt_tokens=%d cache_len_at_call=%s position_ids[0]=%d position_ids[-1]=%d  start==cache_len: %s"
              % (c[0], c[1], c[2], c[3], c[2] == c[1]))
h.remove()
