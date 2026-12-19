"""C1 mechanism: how much of the receiver's attention lands on damaged cache slots?

  python scripts/attention_mass.py --model Qwen/Qwen2.5-7B-Instruct --dataset hotpotqa --condition zeroed --pct 20 --n 20

For each question it builds the sender's cache (the Reasoner's prompt and answer, then its stop token), damages it, appends the
receiver's prompt (the Verifier's, with no passages) and reads the attention weights of the receiver's LAST prompt token
in every layer and head. The mass on the damaged slots is the sum of those weights over the damaged positions.

Conditions (the operators of lakv/cache_corruption.py, pct = percent of the final cache that is damaged):
  zeroed  the last pct% of the cache positions are set to zero, nothing hides them
  padded  zero positions are appended after the real ones (they are pct% of the final cache), nothing hides them
  masked  like zeroed, and the attention mask hides the zeroed positions (the fix). The mass here should be about 0.
  intact  the baseline: the same slots as zeroed, real content kept, nothing hidden. What those slots normally get.

The receiver's positions continue after the damaged cache, as in the pipeline. It needs eager attention (sdpa returns no weights),
so it is slow and memory-hungry on a real model: run it yourself, on the GPU, with a small n first. The tests use a tiny
random model on the CPU only.

Writes results/attention_mass/<model>_<dataset>_<condition><pct>.jsonl (one row per question, with the exact prompts and the
sender's text) and a .summary.json next to it (mean mass per layer and per layer and head).
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)

from harness.condition_plan import DATASET_NAMES, TEMPLATE_WORDINGS  # noqa: E402
from lakv.cache_corruption import apply_corruption, hidden_mask_from_ranges  # noqa: E402
from lakv.pipeline import LAKVPipeline, neutral_prompt_set  # noqa: E402
from lakv.protocol import strip_leading_bos  # noqa: E402
from lakv.run_metadata import git_info, library_versions  # noqa: E402

CONDITIONS = ("zeroed", "padded", "masked", "intact", "antikey1", "antikey2", "antikey4", "meankey")
# meankey (N3 follow-up, 8 Dec): key = +mean of the last 64 real keys before the range (values 0): a "typical" key. The CPU
# test showed antikey fills take MORE attention than zeros, so queries do not point where real keys point; a typical key
# should then score like a typical (low-scoring) real key and take little.
# condition -> (cache_corruption operator, is the damaged range hidden from attention)
# intact: the baseline. The same slots as zeroed (the operator only picks the range), but the real content is kept and
# nothing is hidden, so the mass on them is what those slots get when nothing is wrong (RESULTS_LOG R-017).
# antikey<s> (N3): like zeroed (values stay 0), but each damaged slot's KEY is set to -s times the mean of the last
# ANTIKEY_WINDOW real keys before the damaged range (per layer and KV head, post-RoPE as cached). A query that points
# the way real keys usually point then scores the fill below 0, so the fill should take less attention than a zero key.
CONDITION_OPERATORS = {"zeroed": ("fill", False), "padded": ("pad", False), "masked": ("fill", True),
                       "intact": ("fill", False), "antikey1": ("fill", False), "antikey2": ("fill", False),
                       "antikey4": ("fill", False), "meankey": ("fill", False)}
ANTIKEY_WINDOW = 64
LOGIT_QUANTILES = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]


def antikey_fill(kv, start, end, scale, window=ANTIKEY_WINDOW):
    """Copy of kv whose keys at [start, end) are -scale * mean(keys[start-window:start]); values untouched."""
    if start <= 0:
        raise ValueError("antikey needs real keys before the damaged range")
    out = []
    for k, v in kv:
        k = k.clone()
        ref = k[:, :, max(0, start - window):start, :].float().mean(dim=2, keepdim=True)
        k[:, :, start:end, :] = (-scale * ref).to(k.dtype)
        out.append((k, v))
    return tuple(out)
DEFAULT_TEMPLATE = "v2_neutral_b"
SENDER_MAX_NEW_TOKENS = 64


# ── damage ──────────────────────────────────────────────────────────────────────────────────────────────────────

def damage_cache(kv, condition, pct):
    """(damaged cache, info, hidden). info comes from apply_corruption; hidden is a bool [length] mask of the slots the
    attention mask hides (all False unless the condition is masked). The damaged slots are [info start, info end)."""
    if condition not in CONDITION_OPERATORS:
        raise ValueError(f"condition must be one of {CONDITIONS}, got {condition!r}")
    if not 1 <= pct <= 99:
        raise ValueError(f"pct must be a whole percent from 1 to 99, got {pct}")
    operator, masked = CONDITION_OPERATORS[condition]
    damaged, info = apply_corruption(kv, operator, pct)
    if condition == "intact":
        damaged = kv   # keep the real content; the operator call only fixed the slot range, so it matches zeroed exactly
    length = int(info["length_after"])
    start, end = int(info["modified_start"]), int(info["modified_end"])
    if condition.startswith("antikey"):
        damaged = antikey_fill(damaged, start, end, float(condition[len("antikey"):]))
    elif condition == "meankey":
        damaged = antikey_fill(damaged, start, end, -1.0)   # -(-1) x mean = +mean
    damaged_slots = hidden_mask_from_ranges(length, [(start, end)])
    hidden = damaged_slots if masked else torch.zeros(length, dtype=torch.bool)
    info = dict(info, condition=condition)
    return damaged, info, hidden


def damaged_slots_of(info):
    """Bool [length] of the damaged positions of one damage_cache result, whether or not they are hidden."""
    length = int(info["length_after"])
    return hidden_mask_from_ranges(length, [(int(info["modified_start"]), int(info["modified_end"]))])


# ── attention ───────────────────────────────────────────────────────────────────────────────────────────────────

def mass_on(weights, damaged):
    """Attention mass on the damaged cache slots.

    weights: [heads, keys] attention weights of one layer for one query token. damaged: bool [cache_length], with
    cache_length <= keys (the keys after the cache are the receiver's own tokens). Returns a [heads] tensor."""
    cache_length = int(damaged.shape[0])
    if cache_length > weights.shape[1]:
        raise ValueError(f"{cache_length} cache slots but only {weights.shape[1]} keys")
    return weights[:, :cache_length][:, damaged.to(weights.device)].sum(dim=1)


def split_mass(weights, damaged):
    """(damaged, other cache slots, the receiver's own tokens, total) summed attention weights, each a [heads] tensor."""
    cache_length = int(damaged.shape[0])
    on_damaged = mass_on(weights, damaged)
    cache_total = weights[:, :cache_length].sum(dim=1)
    own = weights[:, cache_length:].sum(dim=1)
    return on_damaged, cache_total - on_damaged, own, weights.sum(dim=1)


class capture_attention_logits:
    """Context manager: records the pre-softmax attention logits of the LAST query row of every attention softmax.

    HF's eager attention computes softmax(q k^T * scale + mask) with torch.nn.functional.softmax over the last dim; this
    wraps that function for the duration of the block and keeps logits[0, :, -1, :] ([heads, keys], float, CPU) of every
    4-D call, in call order (= layer order). Masked keys hold the mask's large negative value, so they drop out of a
    logsumexp. Used by the X1 logit probe (docs/plans/THESIS_DECISION_DEC7.md)."""

    def __init__(self):
        self.rows = []
        self._original = None

    def __enter__(self):
        import torch.nn.functional as F
        self._original = F.softmax
        original = self._original
        rows = self.rows

        def wrapped(input, dim=None, *args, **kwargs):
            if isinstance(input, torch.Tensor) and input.dim() == 4 and dim in (-1, 3):
                rows.append(input[0, :, -1, :].detach().float().cpu())
            return original(input, dim, *args, **kwargs)

        F.softmax = wrapped
        return self

    def __exit__(self, *exc):
        import torch.nn.functional as F
        F.softmax = self._original
        return False


def last_token_weights(model, receiver_ids, damaged_kv, hidden, capture_logits=False):
    """The attention weights [heads, keys] of the receiver's last prompt token, one tensor per layer.
    With capture_logits, returns (weights, logits): the pre-softmax logits of the same rows, one [heads, keys] per layer.

    The receiver's positions continue after the cache. A hidden slot gets attention mask 0 but keeps its position."""
    cache_length = int(damaged_kv[0][0].shape[2])
    n_receiver = len(receiver_ids)
    device = next(model.parameters()).device
    input_ids = torch.tensor([receiver_ids], device=device)
    position_ids = torch.arange(cache_length, cache_length + n_receiver, device=device).unsqueeze(0)
    attention_mask = torch.ones((1, cache_length + n_receiver), dtype=torch.long, device=device)
    attention_mask[0, :cache_length][hidden.to(device)] = 0
    cache = LAKVPipeline._to_dynamic_cache(damaged_kv)
    capture = capture_attention_logits() if capture_logits else None
    with torch.no_grad():
        if capture is not None:
            with capture:
                out = model(input_ids=input_ids, past_key_values=cache, position_ids=position_ids,
                            attention_mask=attention_mask, output_attentions=True, use_cache=True)
        else:
            out = model(input_ids=input_ids, past_key_values=cache, position_ids=position_ids,
                        attention_mask=attention_mask, output_attentions=True, use_cache=True)
    if not out.attentions or out.attentions[0] is None:   # sdpa gives an empty tuple
        raise RuntimeError("the model returned no attention weights: load it with attn_implementation='eager'")
    weights = [layer[0, :, -1, :].float() for layer in out.attentions]
    if capture is None:
        return weights
    if len(capture.rows) != len(weights):
        raise RuntimeError(f"captured {len(capture.rows)} softmax calls for {len(weights)} layers: this model's attention "
                           "does not use torch.nn.functional.softmax once per layer; the logit probe cannot read it")
    return weights, capture.rows


def partition_stats(logits, damaged, n_keys):
    """X1 quantities of one layer from the INTACT run's logits [heads, keys] (keys = cache slots then receiver tokens).

    damaged: bool [cache_length], the slots zeroing would replace (m of them). Returns per-head lists:
      log_z_all       logsumexp over every key
      log_z_kept      logsumexp over the keys zeroing would keep (the undamaged cache slots and the receiver's tokens)
      log_m           log of the number of zeroed slots
      predicted_zero_capture  m / (m + Z_kept) = sigmoid(log m - log Z_kept): the attention the zeroed slots would get
                      if this head's query were unchanged (exact at layer 0, where the query does not depend on the cache)
      max_logit       the largest real logit (where 0 sits relative to it)
      frac_below_zero_kept / _damaged   per head, the share of the real cache keys (kept slots / the slots zeroing would replace)
                      whose logit q.k/sqrt(d) is below 0, i.e. that a zero key would out-score (Experiment 2 part A)
      kept_logit_quantiles   the 1, 5, 25, 50, 75, 95, 99 % points of the kept cache keys' logits, pooled over heads"""
    logits = logits[:, :n_keys].float()
    keep = torch.ones(n_keys, dtype=torch.bool)
    keep[:damaged.shape[0]] = ~damaged.cpu()
    n_cache = int(damaged.shape[0])
    dmg_mask = damaged.cpu()
    cache_logits = logits[:, :n_cache]
    kept_cache = cache_logits[:, ~dmg_mask]
    dmg_cache = cache_logits[:, dmg_mask]
    below_kept = (kept_cache < 0).float().mean(dim=1).tolist() if kept_cache.shape[1] else [float("nan")] * logits.shape[0]
    below_dmg = (dmg_cache < 0).float().mean(dim=1).tolist() if dmg_cache.shape[1] else [float("nan")] * logits.shape[0]
    quantiles = (torch.quantile(kept_cache.flatten(), torch.tensor(LOGIT_QUANTILES)).tolist()
                 if kept_cache.numel() else [float("nan")] * len(LOGIT_QUANTILES))
    m = int(damaged.sum())
    log_z_all = torch.logsumexp(logits, dim=1)
    log_z_kept = torch.logsumexp(logits[:, keep], dim=1)
    log_m = torch.log(torch.tensor(float(max(m, 1))))
    predicted = torch.sigmoid(log_m - log_z_kept) if m > 0 else torch.zeros_like(log_z_kept)
    return {"log_z_all": log_z_all.tolist(), "log_z_kept": log_z_kept.tolist(), "log_m": float(log_m),
            "predicted_zero_capture": predicted.tolist(), "max_logit": logits.max(dim=1).values.tolist(),
            "frac_below_zero_kept": below_kept, "frac_below_zero_damaged": below_dmg, "kept_logit_quantiles": quantiles}


# ── sender and receiver ─────────────────────────────────────────────────────────────────────────────────────────

def chat_ids(tokenizer, system, user, thinking=False):
    """The chat-templated prompt ids of one agent, with the text."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
    return ids, text


def question_only(question):
    """What the receivers see: the question without the passages (the matrix default, hidden_gold all_passages)."""
    marker = "\n\nQuestion: "
    index = question.rfind(marker)
    if index == -1:
        return question
    return question[index + 2:]


def sender_cache(model, tokenizer, system, user, max_new_tokens, stop_id):
    """(kv tuple, prompt text, generated text): the cache of the sender's prompt, answer and stop token (the D3 stream)."""
    prompt_ids, prompt_text = chat_ids(tokenizer, system, user)
    device = next(model.parameters()).device
    prompt = torch.tensor([prompt_ids], device=device)
    with torch.no_grad():
        generated = model.generate(input_ids=prompt, max_new_tokens=max_new_tokens, do_sample=False,
                                   repetition_penalty=1.0)
    new_ids = generated[0, len(prompt_ids):].tolist()
    if new_ids and new_ids[-1] == stop_id:
        new_ids = new_ids[:-1]
    stream = prompt_ids + new_ids + [stop_id]
    with torch.no_grad():
        out = model(input_ids=torch.tensor([stream], device=device), use_cache=True)
    kv = LAKVPipeline._to_tuple(out.past_key_values)
    return kv, prompt_text, tokenizer.decode(new_ids, skip_special_tokens=True)


# ── one question ────────────────────────────────────────────────────────────────────────────────────────────────

def measure_question(model, tokenizer, sample, systems, condition, pct, max_new_tokens=SENDER_MAX_NEW_TOKENS,
                     logits=False):
    """The attention-mass row of one question. systems = (reasoner prompt, verifier prompt).

    logits (X1, intact condition only): also record each head's partition statistics (partition_stats) and the mass on
    the first cache slot (the attention-sink position), per layer."""
    if logits and condition != "intact":
        raise ValueError("the logit probe reads the intact run (it predicts what zeroing would do)")
    stop_id = tokenizer.eos_token_id
    kv, sender_prompt, sender_text = sender_cache(model, tokenizer, systems[0], sample["question"], max_new_tokens, stop_id)
    damaged_kv, info, hidden = damage_cache(kv, condition, pct)
    receiver_ids, receiver_text = chat_ids(tokenizer, systems[1], question_only(sample["question"]))
    receiver_ids = strip_leading_bos(receiver_ids, getattr(tokenizer, "bos_token_id", None))   # no second BOS after a cache (D3)
    captured = last_token_weights(model, receiver_ids, damaged_kv, hidden, capture_logits=logits)
    weights, layer_logits = captured if logits else (captured, None)
    damaged = damaged_slots_of(info)

    on_damaged, on_rest, on_own, total = [], [], [], []
    for layer in weights:
        a, b, c, d = split_mass(layer, damaged)
        on_damaged.append(a.tolist())
        on_rest.append(b.tolist())
        on_own.append(c.tolist())
        total.append(d.tolist())
    n_keys = int(damaged.shape[0]) + len(receiver_ids)
    extra = {}
    if logits:
        stats = [partition_stats(layer, damaged, n_keys) for layer in layer_logits]
        extra = {"logit_stats": stats, "mass_slot0": [layer[:, 0].tolist() for layer in weights]}
    return {**extra, "condition": condition, "pct": pct, "cache_length": int(info["length_after"]),
            "damaged_start": int(info["modified_start"]), "damaged_end": int(info["modified_end"]),
            "n_damaged": int(info["n_modified"]), "n_hidden": int(hidden.sum()),
            "damaged_fraction_of_keys": int(info["n_modified"]) / n_keys,
            "mass_damaged": on_damaged, "mass_rest_of_cache": on_rest, "mass_own_prompt": on_own, "mass_total": total,
            "sender_prompt": sender_prompt, "sender_text": sender_text, "receiver_prompt": receiver_text}


# ── summary ─────────────────────────────────────────────────────────────────────────────────────────────────────

def mean_matrix(rows, key):
    """Mean over questions of rows[i][key] ([layers][heads]) as a nested list."""
    n_layers = len(rows[0][key])
    n_heads = len(rows[0][key][0])
    return [[sum(row[key][layer][head] for row in rows) / len(rows) for head in range(n_heads)] for layer in range(n_layers)]


def summarize(rows):
    """Mean mass on damaged slots per layer and head, per layer (mean over heads), and overall, plus the uniform baseline."""
    if not rows:
        raise ValueError("no rows to summarize")
    matrix = mean_matrix(rows, "mass_damaged")
    per_layer = [sum(heads) / len(heads) for heads in matrix]
    extra = {}
    if "logit_stats" in rows[0]:
        n_layers = len(rows[0]["logit_stats"])

        def layer_mean(key, transform=None):
            pick = transform or (lambda s, h: s[key][h])
            return [sum(pick(r["logit_stats"][layer], h) for r in rows for h in range(len(r["logit_stats"][layer][key])))
                    / sum(len(r["logit_stats"][layer][key]) for r in rows) for layer in range(n_layers)]

        predicted = layer_mean("predicted_zero_capture")
        extra = {"predicted_zero_capture_per_layer": predicted,
                 "predicted_zero_capture_mean": sum(predicted) / n_layers,
                 "log_z_kept_minus_log_m_per_layer": layer_mean("log_z_kept", lambda s, h: s["log_z_kept"][h] - s["log_m"]),
                 "max_logit_per_layer": layer_mean("max_logit"),
                 "predicted_zero_capture_per_layer_head": mean_matrix(
                     [{"p": [s["predicted_zero_capture"] for s in r["logit_stats"]]} for r in rows], "p"),
                 "mass_slot0_per_layer_head": mean_matrix(rows, "mass_slot0")}
        if "frac_below_zero_kept" in rows[0]["logit_stats"][0]:
            extra["frac_below_zero_kept_per_layer"] = layer_mean("frac_below_zero_kept")
            extra["frac_below_zero_damaged_per_layer"] = layer_mean("frac_below_zero_damaged")
            extra["frac_below_zero_kept_per_layer_head"] = mean_matrix(
                [{"p": [s["frac_below_zero_kept"] for s in r["logit_stats"]]} for r in rows], "p")
            extra["kept_logit_quantiles"] = LOGIT_QUANTILES
            extra["kept_logit_quantiles_per_layer"] = [
                [sum(r["logit_stats"][layer]["kept_logit_quantiles"][i] for r in rows) / len(rows)
                 for i in range(len(LOGIT_QUANTILES))] for layer in range(n_layers)]
    return {**extra, "n_questions": len(rows), "condition": rows[0]["condition"], "pct": rows[0]["pct"],
            "mass_damaged_per_layer_head": matrix, "mass_damaged_per_layer": per_layer,
            "mass_damaged_mean": sum(per_layer) / len(per_layer),
            "mass_own_prompt_per_layer": [sum(h) / len(h) for h in mean_matrix(rows, "mass_own_prompt")],
            "damaged_fraction_of_keys_mean": sum(row["damaged_fraction_of_keys"] for row in rows) / len(rows),
            "max_total_mass_error": max(abs(value - 1.0) for row in rows for layer in row["mass_total"] for value in layer)}


# ── main ────────────────────────────────────────────────────────────────────────────────────────────────────────

def output_stem(model_name, dataset, condition, pct, logits=False):
    return f"{model_name.split('/')[-1]}_{dataset}_{condition}{pct}" + ("_logits" if logits else "")


def run(model, tokenizer, samples, systems, condition, pct, out_path, meta, max_new_tokens=SENDER_MAX_NEW_TOKENS,
        logits=False):
    """Measure every sample, write one JSONL row each, then the summary. Returns (rows, summary)."""
    folder = os.path.dirname(out_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    rows = []
    with open(out_path, "w") as f:
        for qid, sample in samples:
            row = measure_question(model, tokenizer, sample, systems, condition, pct, max_new_tokens, logits=logits)
            row.update(qid=qid, gold=str(sample["answer"]), **meta)
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
            print(f"  question {qid}: mean mass on damaged slots {sum(sum(l) / len(l) for l in row['mass_damaged']) / len(row['mass_damaged']):.4f} "
                  f"(damaged share of keys {row['damaged_fraction_of_keys']:.3f})")
    summary = dict(summarize(rows), meta=meta)
    with open(out_path.replace(".jsonl", ".summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return rows, summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASET_NAMES))
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--pct", type=int, default=20, help="percent of the final cache that is damaged (1 to 99)")
    parser.add_argument("--template", default=DEFAULT_TEMPLATE, choices=sorted(TEMPLATE_WORDINGS))
    parser.add_argument("--sender_tokens", type=int, default=SENDER_MAX_NEW_TOKENS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", default=os.path.join("results", "attention_mass"))
    parser.add_argument("--logits", action="store_true",
                        help="X1: with --condition intact, also record each head's partition statistics and the "
                             "predicted attention on zeroed slots (output stem gets _logits)")
    return parser.parse_args(argv)


def load_samples(dataset, n):
    """[(qid, sample)] of the first n test questions of a dataset (the matrix's test split)."""
    from harness.condition_runner import load_data
    sys.path.insert(0, os.path.join(ROOT, "search"))
    from hp_common import get_question_ids
    data = load_data(DATASET_NAMES[dataset])
    return [(qid, data[qid]) for qid in get_question_ids(dataset, "test")[:n]]


def main(argv=None):
    args = parse_args(argv)
    from run import load_model
    model, tokenizer = load_model(args.model, args.device, attn_implementation="eager")
    prompts = neutral_prompt_set(DATASET_NAMES[args.dataset], TEMPLATE_WORDINGS[args.template])
    systems = (prompts[0], prompts[1])
    meta = {"model": args.model, "dataset": args.dataset, "template": args.template, "n": args.n, "seed": 0,
            "versions": library_versions(), **git_info()}
    if args.logits and args.condition != "intact":
        raise SystemExit("--logits needs --condition intact")
    out_path = os.path.join(args.output_dir,
                            output_stem(args.model, args.dataset, args.condition, args.pct, args.logits) + ".jsonl")
    print(f"{args.condition} {args.pct}% on {args.model}, {args.dataset}, n={args.n} -> {out_path}")
    _rows, summary = run(model, tokenizer, load_samples(args.dataset, args.n), systems, args.condition, args.pct,
                         out_path, meta, args.sender_tokens, logits=args.logits)
    print(f"mean attention mass on damaged slots: {summary['mass_damaged_mean']:.4f} "
          f"(damaged share of keys {summary['damaged_fraction_of_keys_mean']:.3f})")
    if args.logits:
        print(f"predicted mass on the same slots if zeroed (from intact logits): "
              f"{summary['predicted_zero_capture_mean']:.4f}")


if __name__ == "__main__":
    main()
