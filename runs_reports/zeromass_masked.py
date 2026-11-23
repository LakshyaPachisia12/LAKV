"""Step 3 (overnight 6): same measurement as zeromass.py (attention mass of the last prompt position on the
zero-filled positions, eager attention, CPU, mean over heads, per layer group) but with the attention mask set to 0
on exactly the modified positions, for pad10 / fill15 / fill25. Also prints the unmasked value for reference.
Run from the matched-donor worktree."""
import os, sys, json, time
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, ".")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from lakv.cache_corruption import apply_corruption, hidden_mask_from_log
from lakv.recursive_pipeline import AGGREGATOR_SYSTEM_PROMPT, RecursiveKVPipeline

POOL = "C:/Users/Student5/Projects/LAKV_runs/pools/fanin_probe/fanin_length_matched"
idx = json.load(open(POOL + "/index.json", encoding="utf-8"))["index"]["0"]
entry = [e for e in idx if e["text"].startswith("Who is older, Annie Morton")][0]
kv = torch.load(POOL + "/" + entry["path"], map_location="cpu", weights_only=True)["kv"]
L = int(kv[0][0].shape[2])
name = "Qwen/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(name, local_files_only=True, dtype=torch.bfloat16,
                                             attn_implementation="eager").eval()
msgs = [{"role": "system", "content": AGGREGATOR_SYSTEM_PROMPT},
        {"role": "user", "content": "Question: " + entry["text"]}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
P = ids.shape[1]
n_layers = model.config.num_hidden_layers
groups = [(0, 7), (7, 14), (14, 21), (21, 28)]
rows, per_layer = [], {}
for op, pct in (("pad", 10), ("fill", 15), ("fill", 25)):
    cache_kv, info = apply_corruption(kv, op, pct)
    Lc = int(cache_kv[0][0].shape[2])
    log = {"mode": f"real_{op}{pct}", "target": "real", **info}
    hidden = hidden_mask_from_log(log)
    zero = torch.nonzero(hidden).flatten().tolist()
    zk = cache_kv[0][0][0, 0, :, :].abs().sum(-1) == 0
    assert sorted(torch.nonzero(zk).flatten().tolist()) == zero or op == "fill"   # pad: hidden == the all-zero keys
    for masked in (False, True):
        cache = RecursiveKVPipeline._to_dynamic_cache(cache_kv)
        pos = torch.arange(Lc, Lc + P).unsqueeze(0)
        mask = torch.ones((1, Lc + P), dtype=torch.long)
        if masked:
            mask[0, :Lc][hidden] = 0
        t0 = time.time()
        with torch.no_grad():
            out = model(input_ids=ids, past_key_values=cache, position_ids=pos, attention_mask=mask,
                        use_cache=True, output_attentions=True)
        mass = [float(out.attentions[l][0, :, -1, :].float()[:, zero].sum(dim=-1).mean()) for l in range(n_layers)]
        per_layer[f"{op}{pct}_{'masked' if masked else 'unmasked'}"] = mass
        mx = max(float(out.attentions[l][0, :, -1, :].float()[:, zero].max()) for l in range(n_layers))
        rows.append([f"{op} {pct}% {'MASKED' if masked else 'unmasked'}", f"{len(zero)}/{Lc + P}"]
                    + [f"{sum(mass[a:b]) / (b - a):.6f}" for a, b in groups] + [f"{sum(mass) / n_layers:.6f}", f"{mx:.3g}"])
        print("done", rows[-1], f"{time.time() - t0:.0f}s", flush=True)
hdr = ["arm", "zero keys / total keys"] + [f"layers {a}-{b - 1}" for a, b in groups] + ["all layers", "max single weight"]
w = [max(len(r[i]) for r in rows + [hdr]) for i in range(len(hdr))]
lines = ["Mean attention mass on zero-filled positions (last prompt position; mean over heads; mean over layers in group)",
         " | ".join(h.ljust(w[i]) for i, h in enumerate(hdr))]
lines += [" | ".join(c.ljust(w[i]) for i, c in enumerate(r)) for r in rows]
txt = "\n".join(lines)
print(txt)
open("C:/Users/Student5/Projects/LAKV_runs/zeromass_masked_table.txt", "w", encoding="utf-8").write(txt + "\n")
json.dump(per_layer, open("C:/Users/Student5/Projects/LAKV_runs/zeromass_masked_per_layer.json", "w"))
