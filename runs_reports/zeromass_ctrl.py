"""Step 3: attention mass on zero-filled cache positions (CPU, eager attention).
Receiver = the fan-in aggregator prompt on a SAVED real cache (pools/fanin_probe, child 0). The
quantity: for the LAST prompt position (the position that produces the receiver's first generated
token), the attention weight summed over the zero-filled key positions, averaged over heads, per layer.
Run from the matched-donor worktree."""
import os, sys, json, time
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, ".")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from lakv.cache_corruption import apply_corruption
from lakv.recursive_pipeline import AGGREGATOR_SYSTEM_PROMPT, RecursiveKVPipeline

POOL = "C:/Users/Student5/Projects/LAKV_runs/pools/fanin_probe/fanin_length_matched"
idx = json.load(open(POOL + "/index.json", encoding="utf-8"))["index"]["0"]
entry = [e for e in idx if e["text"].startswith("Who is older, Annie Morton")][0]
kv = torch.load(POOL + "/" + entry["path"], map_location="cpu", weights_only=True)["kv"]
L = int(kv[0][0].shape[2])
print("saved cache:", entry["text"], "| positions", L, "| dtype", kv[0][0].dtype, flush=True)

name = "Qwen/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(name, local_files_only=True, dtype=torch.bfloat16,
                                             attn_implementation="eager").eval()
print("model loaded on CPU in %.0fs" % (time.time() - t0), flush=True)
msgs = [{"role": "system", "content": AGGREGATOR_SYSTEM_PROMPT},
        {"role": "user", "content": "Question: " + entry["text"]}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
P = ids.shape[1]
n_layers = model.config.num_hidden_layers
groups = [(0, 7), (7, 14), (14, 21), (21, 28)]
rows, per_layer = [], {}
for pct in (5, 25):
    _, info = apply_corruption(kv, "fill", pct)
    zero = list(range(info["modified_start"], info["modified_end"]))
    cache = RecursiveKVPipeline._to_dynamic_cache(kv)          # REAL cache, nothing zeroed
    pos = torch.arange(L, L + P).unsqueeze(0)
    mask = torch.ones((1, L + P), dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=ids, past_key_values=cache, position_ids=pos, attention_mask=mask,
                    use_cache=True, output_attentions=True)
    mass = []
    for l in range(n_layers):
        a_ = out.attentions[l][0, :, -1, :].float()
        mass.append(float(a_[:, zero].sum(dim=-1).mean()))
    rows.append([f"CONTROL real cache, positions of fill {pct}%", f"{len(zero)}/{L + P}"] + [f"{sum(mass[x:y]) / (y - x):.4f}" for x, y in groups] + [f"{sum(mass) / n_layers:.4f}"])
hdr = ["arm", "zero keys / total keys"] + [f"layers {a}-{b - 1}" for a, b in groups] + ["all layers"]
w = [max(len(r[i]) for r in rows + [hdr]) for i in range(len(hdr))]
lines = ["Mean attention mass on zero-filled positions (last prompt position -> first generated token; mean over heads; mean over layers in group)",
         " | ".join(h.ljust(w[i]) for i, h in enumerate(hdr))]
lines += [" | ".join(c.ljust(w[i]) for i, c in enumerate(r)) for r in rows]
txt = "\n".join(lines)
print(txt)
open("C:/Users/Student5/Projects/LAKV_runs/zeromass_control_table.txt", "w", encoding="utf-8").write(txt + "\n")
json.dump({"entry": entry["text"], "cache_len": L, "prompt_len": P, "per_layer": per_layer},
          open("C:/Users/Student5/Projects/LAKV_runs/zeromass_control_per_layer.json", "w"))
