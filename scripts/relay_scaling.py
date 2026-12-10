"""N2 + N8 (docs/plans/EXPERIMENT_LIST_DEC7.md): when does passing the cache save time, as the relay grows and as more
receivers read it?

  python scripts/relay_scaling.py --model Qwen/Qwen2.5-7B-Instruct --lengths 1000 2000 4000 8000 16000 --n 5

For each of the first n QuALITY articles and each relay length L, the sender's relay is the article cut to L tokens.
The sender prefills it ONCE. Then one receiver turn (a short question prompt, then the first answer token) is timed in
two ways, interleaved, with CUDA syncs:
  cache  the receiver continues from (a copy of) the sender's cache: it prefills only its own prompt
  text   the receiver gets the same L tokens as text: it prefills L + its prompt from scratch (same content, B1-style)
Repeats --reps times; the median is kept. Peak GPU memory of each path is recorded, and the cache's size in bytes.

Fan-out (N8) is computed from these single-receiver times, not run concurrently:
  total_cache(K) = sender_prefill + K * cache_receiver        total_text(K) = K * text_receiver
(the text path does not need the sender's prefill: each receiver re-reads the text itself). The memory column says what
K concurrent receivers would hold: K copies of the cache, or K text prefills. Bytes sent: the cache is MBs, text KBs.

Memory-safe prefill (R-050): every prefill runs in chunks of --chunk tokens (default 1024) and asks the model for the LAST
position's logits only (logits_to_keep=1). The first version computed logits for all L positions (L x vocab, about 7 GB at
8000 tokens) in one pass; its text path peaked at 30-33 GB on a 24 GB card, spilled into shared memory and gave 20-290 s
receiver times (R-047, not citable). Now max_memory_allocated() is recorded per path and per length, attention is checked to
be sdpa, and the run exits non-zero if any peak exceeds --peak_limit_gb (default 20), so a spill cannot go unnoticed.

Timing only, no accuracy. Writes results/relay_scaling/<model>.jsonl (one row per article, length and path) and a
.summary.json (medians per length and the fan-out table for K = 1, 2, 4, 8).
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch
from transformers import DynamicCache

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)

from lakv.pipeline import LAKVPipeline  # noqa: E402

FANOUT_K = (1, 2, 4, 8)
CHUNK = 1024
PEAK_LIMIT_GB = 20.0
RECEIVER_PROMPT = "\n\nBased on the document above, what is the main topic? Answer in one sentence."


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _peak_reset(device):
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()


def _peak(device):
    return torch.cuda.max_memory_allocated() if str(device).startswith("cuda") else 0


def _peak_reserved(device):
    return torch.cuda.max_memory_reserved() if str(device).startswith("cuda") else 0


def cache_bytes(kv):
    return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv)


def copy_cache(kv):
    return tuple((k.clone(), v.clone()) for k, v in kv)


def prefill(model, ids, past=None, past_len=0, chunk=CHUNK):
    """Prefill ids in chunks (continuing from the tuple cache `past`, which holds past_len positions, if given).

    Only the last position's logits are computed. Returns (DynamicCache, argmax token id after the last position)."""
    device = ids.device
    cache = DynamicCache() if past is None else LAKVPipeline._to_dynamic_cache(past)
    token = None
    for start in range(0, ids.shape[1], chunk):
        part = ids[:, start:start + chunk]
        end = past_len + start + part.shape[1]
        positions = torch.arange(past_len + start, end, device=device).unsqueeze(0)
        mask = torch.ones(1, end, dtype=torch.long, device=device)
        out = model(input_ids=part, past_key_values=cache, position_ids=positions, attention_mask=mask,
                    use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        token = int(out.logits[0, -1].argmax())
    return cache, token


def first_token(model, ids, past=None, past_len=0, chunk=CHUNK):
    """Argmax token after ids (continuing from past if given), via chunked prefill."""
    return prefill(model, ids, past, past_len, chunk)[1]


def time_one(fn, device):
    _sync(device)
    start = time.perf_counter()
    result = fn()
    _sync(device)
    return time.perf_counter() - start, result


def measure(model, tokenizer, document, length, reps, device, chunk=CHUNK):
    """One article at one relay length: sender prefill, cache receiver, text receiver (median seconds, peak bytes)."""
    doc_ids = tokenizer(document, add_special_tokens=False)["input_ids"][:length]
    if len(doc_ids) < length:
        return None
    relay = torch.tensor([doc_ids], device=device)
    recv = torch.tensor([tokenizer(RECEIVER_PROMPT, add_special_tokens=False)["input_ids"]], device=device)

    def sender():
        with torch.no_grad():
            return LAKVPipeline._to_tuple(prefill(model, relay, chunk=chunk)[0])

    _peak_reset(device)
    sender_s, kv = time_one(sender, device)
    sender_peak, sender_reserved = _peak(device), _peak_reserved(device)
    times = {"cache": [], "text": []}
    peaks = {"cache": 0, "text": 0}
    reserved = {"cache": 0, "text": 0}
    tokens = {}
    for _ in range(reps):
        for path in ("cache", "text"):   # interleaved, so drift hits both paths alike
            past = copy_cache(kv) if path == "cache" else None
            _peak_reset(device)
            with torch.no_grad():
                if path == "cache":
                    secs, tok = time_one(lambda: first_token(model, recv, past, length, chunk), device)
                else:
                    secs, tok = time_one(lambda: first_token(model, torch.cat([relay, recv], dim=1), chunk=chunk), device)
            times[path].append(secs)
            peaks[path] = max(peaks[path], _peak(device))
            reserved[path] = max(reserved[path], _peak_reserved(device))
            tokens[path] = tok
            del past
    return {"length": length, "sender_prefill_s": sender_s,
            "cache_receiver_s": statistics.median(times["cache"]), "text_receiver_s": statistics.median(times["text"]),
            "cache_peak_bytes": peaks["cache"], "text_peak_bytes": peaks["text"], "cache_bytes": cache_bytes(kv),
            "sender_peak_bytes": sender_peak, "cache_reserved_bytes": reserved["cache"], "text_reserved_bytes": reserved["text"],
            "sender_reserved_bytes": sender_reserved, "chunk": chunk,
            "text_bytes": len(tokenizer.decode(doc_ids).encode("utf-8")), "receiver_prompt_tokens": recv.shape[1],
            "same_first_token": tokens.get("cache") == tokens.get("text")}


def fanout(row, k):
    """Total seconds for K receivers of one relay, cache vs text (sequential receivers)."""
    return {"K": k, "cache_total_s": row["sender_prefill_s"] + k * row["cache_receiver_s"],
            "text_total_s": k * row["text_receiver_s"]}


def summarize(rows):
    by_len = {}
    for row in rows:
        by_len.setdefault(row["length"], []).append(row)
    out = {}
    for length, group in sorted(by_len.items()):
        med = {key: statistics.median(r[key] for r in group)
               for key in ("sender_prefill_s", "cache_receiver_s", "text_receiver_s", "cache_bytes", "text_bytes",
                           "cache_peak_bytes", "text_peak_bytes", "sender_peak_bytes", "cache_reserved_bytes",
                           "text_reserved_bytes", "sender_reserved_bytes")}
        out[str(length)] = dict(med, n=len(group), speedup_per_receiver=med["text_receiver_s"] / med["cache_receiver_s"],
                                same_first_token=sum(r["same_first_token"] for r in group),
                                fanout=[fanout(dict(med, length=length), k) for k in FANOUT_K])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[1000, 2000, 4000, 8000, 16000])
    parser.add_argument("--n", type=int, default=5, help="number of QuALITY articles (each at every length)")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", default=os.path.join("results", "relay_scaling_v2"),
                        help="the first (spilled) run lives in results/relay_scaling and is never overwritten")
    parser.add_argument("--chunk", type=int, default=CHUNK, help="prefill chunk size in tokens")
    parser.add_argument("--peak_limit_gb", type=float, default=PEAK_LIMIT_GB,
                        help="exit non-zero if max_memory_allocated of any path exceeds this (no shared-memory spill)")
    args = parser.parse_args(argv)

    from harness.condition_plan import DATASET_NAMES
    from harness.condition_runner import load_data
    from run import load_model
    model, tokenizer = load_model(args.model, args.device)
    attn = getattr(model.config, "_attn_implementation", None)
    if attn != "sdpa":
        raise SystemExit(f"expected sdpa attention, the model uses {attn!r}")
    resident_gb = torch.cuda.memory_allocated() / 2**30 if args.device.startswith("cuda") else 0.0
    print(f"  attention {attn}, chunk {args.chunk}, model resident {resident_gb:.1f} GB, peak limit {args.peak_limit_gb} GB")
    articles, seen = [], set()
    for sample in load_data(DATASET_NAMES["longctx"]):
        if sample["article_id"] not in seen:   # distinct articles, longest relays first
            seen.add(sample["article_id"])
            articles.append(sample["question"])
    articles.sort(key=len, reverse=True)
    os.makedirs(args.output_dir, exist_ok=True)
    stem = os.path.join(args.output_dir, args.model.split("/")[-1])
    rows = []
    with open(stem + ".jsonl", "w") as f:
        for i, document in enumerate(articles[:args.n]):
            for length in args.lengths:
                row = measure(model, tokenizer, document, length, args.reps, args.device, args.chunk)
                if row is None:
                    print(f"  article {i}: shorter than {length} tokens, skipped")
                    continue
                row["article"] = i
                f.write(json.dumps(row) + "\n")
                f.flush()
                rows.append(row)
                print(f"  article {i} L={length}: cache {row['cache_receiver_s']:.3f}s  text {row['text_receiver_s']:.3f}s  "
                      f"sender {row['sender_prefill_s']:.3f}s  cache {row['cache_bytes'] / 2**20:.0f} MB  "
                      f"peak GB sender/cache/text {row['sender_peak_bytes'] / 2**30:.1f}/{row['cache_peak_bytes'] / 2**30:.1f}/"
                      f"{row['text_peak_bytes'] / 2**30:.1f}")
    worst = max((max(r["sender_peak_bytes"], r["cache_peak_bytes"], r["text_peak_bytes"]) for r in rows), default=0) / 2**30
    worst_reserved = max((max(r["sender_reserved_bytes"], r["cache_reserved_bytes"], r["text_reserved_bytes"]) for r in rows),
                         default=0) / 2**30
    summary = {"model": args.model, "reps": args.reps, "attn_implementation": attn, "chunk": args.chunk,
               "model_resident_gb": resident_gb, "peak_limit_gb": args.peak_limit_gb,
               "worst_peak_allocated_gb": worst, "worst_peak_reserved_gb": worst_reserved,
               "within_limit": worst < args.peak_limit_gb, "per_length": summarize(rows)}
    with open(stem + ".summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: {"speedup": round(v["speedup_per_receiver"], 2), "n": v["n"]}
                      for k, v in summary["per_length"].items()}))
    print(f"worst peak allocated {worst:.1f} GB (reserved {worst_reserved:.1f} GB), limit {args.peak_limit_gb} GB")
    if not summary["within_limit"]:
        raise SystemExit(f"peak memory {worst:.1f} GB exceeds the {args.peak_limit_gb} GB limit: timings may include a spill")


if __name__ == "__main__":
    main()
