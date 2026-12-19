"""Payload size of a relay, cache vs text, from the content-matched (b1) logs. CPU only, no model.

For each receiver hop h (1 = Verifier, 2 = Finalizer) of each question in the real cache arm:
  cache payload   = relayed tokens x bytes per token, bytes per token = 2 (K and V) x layers x KV heads x head_dim x 2 (bf16);
                    relayed tokens = b1_relay[h].cache_len (equal to the text arm's token count, checked per hop)
  same-content text payload = UTF-8 bytes of the stream that cache holds: every earlier agent's prompt + output
  message text payload      = UTF-8 bytes of the previous agent's output only (the message-style text relay)
Usage: python relay_payload_sizes.py   (paths below)
"""
import glob
import json
import os
import statistics

# layers from each log's model_info (checked); KV heads and head_dim from the published model configs
MODELS = {
    "Qwen2.5-7B-Instruct": (28, 4, 128),
    "Mistral-7B-Instruct-v0.3": (32, 8, 128),
    "Qwen3-8B": (36, 8, 128),
    "Llama-3.1-8B-Instruct": (32, 8, 128),
    "Qwen2.5-14B-Instruct": (48, 8, 128),
}
LOCAL = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\logs\run_condition"
MODAL = r"C:\Users\Student5\Projects\LAKV_backup\modal_20261213\logs_run_condition"


def bytes_per_token(model):
    layers, kv_heads, head_dim = MODELS[model]
    return 2 * layers * kv_heads * head_dim * 2


def rows(path):
    last = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        last[r["qid"]] = r
    return list(last.values())


def model_of(path):
    folder = os.path.basename(os.path.dirname(path))
    return next(m for m in MODELS if folder.startswith(m))


paths = []
for root in (LOCAL, MODAL):
    paths += glob.glob(os.path.join(root, "*", "*_A_nopass_b1_*b1_seed0.jsonl"))
print(f"{'setting':44s} {'n':>4s} {'KV/token':>9s} {'hop tokens':>10s} {'cache MB/q':>10s} {'text KB/q':>9s} "
      f"{'msg KB/q':>8s} {'cache/text':>10s} {'final-cache MB':>14s}")
for path in sorted(paths):
    model = model_of(path)
    bpt = bytes_per_token(model)
    cache_b, text_b, msg_b, toks, final_b = [], [], [], [], []
    mismatch = 0
    for r in rows(path):
        relay = r.get("b1_relay") or {}
        agents = r.get("agents") or []
        qc = qt = qm = qtok = 0
        qfinal = 0
        for h in (1, 2):
            entry = relay.get(str(h)) or relay.get(h)
            if not entry or len(agents) <= h:
                continue
            mismatch += entry["cache_len"] != entry["text_len"]
            qtok += entry["cache_len"]
            qc += entry["cache_len"] * bpt
            qt += sum(len((a["prompt"] + a["output"]).encode("utf-8")) for a in agents[:h])
            qm += len(agents[h - 1]["output"].encode("utf-8"))
            qfinal = entry["cache_len"] * bpt
        if qtok:
            cache_b.append(qc); text_b.append(qt); msg_b.append(qm); toks.append(qtok / 2); final_b.append(qfinal)
    name = os.path.basename(os.path.dirname(path)).split("_")[0] + " " + os.path.basename(path).split("_")[0]
    print(f"{name:44s} {len(cache_b):4d} {bpt/1024:7.0f}KB {statistics.mean(toks):10.0f} "
          f"{statistics.mean(cache_b)/2**20:10.1f} {statistics.mean(text_b)/1024:9.1f} {statistics.mean(msg_b)/1024:8.1f} "
          f"{statistics.mean(cache_b)/statistics.mean(text_b):9.0f}x {statistics.mean(final_b)/2**20:14.1f}" + (f"  (cache_len != text_len on {mismatch} hops)" if mismatch else ""))

