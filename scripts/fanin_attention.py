"""X3 mechanism (docs/plans/THESIS_DECISION_DEC7.md): how the fan-in aggregator divides its attention between the two
children's blocks under each merge strategy.

  python scripts/fanin_attention.py --model Qwen/Qwen2.5-7B-Instruct --n 50

For each question it replays the two children that the real arm of the fan-in cell logged (exact replay, as the merge
arms do), merges their caches with each strategy, appends the aggregator's prompt (as the merge arms build it, no
re-encoded findings) and reads the attention of the aggregator's LAST prompt token in every layer and head:
  mass_child0, mass_child1   summed attention on each child's block of the merged cache
  mass_own                   on the aggregator's own prompt tokens
It also records which child's output contains the gold answer (normalised substring), so the analysis can test whether
accuracy by child group follows each block's share of attention.

Strategies: concat, right_aligned, left_aligned, right_gap500, right_gap1000, block_bias_b2 (the merge arms' settings).
Eager attention is needed (sdpa returns no weights), so this is a GPU job. The real arm's log must exist (run
p2_fanin_merge_<model>_n300 first). Writes results/fanin_attention/<model>_n<n>.jsonl and a .summary.json.

Wave A (docs/reassessment/RESULTS_LOG.md R-064) adds K children and two entropies, per layer and head:
  entropy_keys       entropy of the attention over the relayed keys (renormalised over them) / log(number of keys), so it
                     does not rise just because more children bring more keys
  entropy_children   entropy of each child's share of that attention / log K: 1 = the children are read equally
and the pruned merges pruned_concat / pruned_right_aligned (--prune_percent):

  python scripts/fanin_attention.py --model Qwen/Qwen2.5-7B-Instruct --n 50 --first_qid 100 --n_children 4 \
      --prune_percent 20 --strategies concat right_aligned pruned_concat pruned_right_aligned
"""
import argparse
import json
import math
import os
import re
import string
import sys
from pathlib import Path

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)

from harness.condition_plan import make_plan  # noqa: E402
from harness.condition_runner import LOG_ROOT, condition_log_path, read_log  # noqa: E402
from harness.fanin_runner import N_CHILDREN, fanin_config, saved_child_records  # noqa: E402
from lakv.fanin_prune import merge_pruned_kv  # noqa: E402
from lakv.protocol import resolve_switches  # noqa: E402
from lakv.recursive_pipeline import RecursiveKVPipeline, block_bias_spans, merge_extra_shifts  # noqa: E402
from lakv.span_mask import relay_span_mask  # noqa: E402

# name -> (merge strategy, bias or gap): the same settings as harness/fanin_arms.py MERGE_ARMS
STRATEGIES = {"concat": ("concat", 0.0), "right_aligned": ("right_aligned", 0.0), "left_aligned": ("left_aligned", 0.0),
              "right_gap500": ("right_gap", 500.0), "right_gap1000": ("right_gap", 1000.0),
              "block_bias_b2": ("block_bias", 2.0)}
# Wave A: name -> merge strategy of the pruned children
PRUNED_STRATEGIES = {"pruned_concat": "concat", "pruned_right_aligned": "right_aligned"}


def normalise(text):
    text = "".join(c for c in (text or "").lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def gold_group(children, gold):
    """Which child's output contains the gold answer: 'child<i>', 'both' (two or more), 'neither' or 'yesno'."""
    g = normalise(gold)
    if g in ("yes", "no"):
        return "yesno"
    hits = [bool(g) and g in normalise(child.get("output", "")) for child in children]
    if sum(hits) > 1:
        return "both"
    return f"child{hits.index(True)}" if any(hits) else "neither"


def block_masses(weights, lengths):
    """weights [heads, keys] of one layer; lengths of the child blocks (in merge order). -> dict of [heads] lists."""
    out, start = {}, 0
    for index, length in enumerate(lengths):
        out[f"mass_child{index}"] = weights[:, start:start + length].sum(dim=1).tolist()
        start += length
    out["mass_own"] = weights[:, start:].sum(dim=1).tolist()
    return out


def normalised_entropy(p):
    """Entropy of each row of p (non-negative, summing to 1) divided by log(number of columns): 0..1."""
    if p.shape[1] < 2:
        return torch.zeros(p.shape[0])
    return -(p * p.clamp_min(1e-30).log()).sum(dim=1) / math.log(p.shape[1])


def relay_entropies(weights, lengths):
    """The two entropies of one layer's [heads, keys] weights over the relayed keys. -> dict of [heads] lists."""
    weights = weights.double()
    relay = weights[:, :sum(lengths)]
    relay = relay / relay.sum(dim=1, keepdim=True).clamp_min(1e-30)
    shares = torch.stack([block.sum(dim=1) for block in torch.split(relay, list(lengths), dim=1)], dim=1)
    return {"entropy_keys": normalised_entropy(relay).tolist(), "entropy_children": normalised_entropy(shares).tolist()}


def aggregator_weights(pipe, question, merged, layer_spans):
    """Attention weights [heads, keys] of the aggregator's last prompt token, one per layer."""
    input_ids = pipe._without_leading_bos(pipe._build_prompt_ids(pipe._aggregator_system_prompt(), f"Question: {question}"))
    cache_len = int(merged[0][0].shape[2])
    n = input_ids.shape[1]
    position_ids = torch.arange(cache_len, cache_len + n, device=pipe.device).unsqueeze(0)
    attention_mask = torch.ones((1, cache_len + n), dtype=torch.long, device=pipe.device)
    with relay_span_mask(pipe.model, layer_spans), torch.no_grad():
        out = pipe.model(input_ids=input_ids, past_key_values=pipe._to_dynamic_cache(merged), position_ids=position_ids,
                         attention_mask=attention_mask, output_attentions=True, use_cache=True)
    if not out.attentions or out.attentions[0] is None:
        raise RuntimeError("no attention weights: load the model with attn_implementation='eager'")
    return [layer[0, :, -1, :].float() for layer in out.attentions]


def measure(pipe, row, strategies, n_children=N_CHILDREN, prune_percent=None):
    children = saved_child_records(row["agents"], n_children)   # never the aggregator's record (RESULTS_LOG R-077 note)
    kvs = [pipe.rebuild_child_kv(child) for child in children]
    full = [int(kv[0][0].shape[2]) for kv in kvs]
    out = {"qid": row["qid"], "gold": row["gold"], "gold_group": gold_group(children, row["gold"]),
           "child_cache_lens": full, "strategies": {}}
    keeps = None
    if any(name in PRUNED_STRATEGIES for name in strategies):
        if not prune_percent:
            raise ValueError("the pruned strategies need a prune percent")
        keeps = [pipe.child_keep_positions(row["question"], child, i, full[i], "top", prune_percent / 100)[0]
                 for i, child in enumerate(children)]
    for name in strategies:
        spans = None
        if name in PRUNED_STRATEGIES:
            lengths = [len(keep) for keep in keeps]
            merged = merge_pruned_kv(kvs, keeps, pipe._get_rope_theta(),
                                     extra_shifts=merge_extra_shifts(PRUNED_STRATEGIES[name], lengths))
        else:
            strategy, value = STRATEGIES[name]
            lengths = full
            merged = pipe.merge_child_kv(kvs, rope_theta=pipe._get_rope_theta(),
                                         extra_shifts=merge_extra_shifts(strategy, lengths, value))
            if strategy == "block_bias":
                spans = block_bias_spans(lengths, value, pipe.model.config.num_hidden_layers)
        per_layer = [dict(block_masses(w, lengths), **relay_entropies(w, lengths))
                     for w in aggregator_weights(pipe, row["question"], merged, spans)]
        out["strategies"][name] = {key: [layer[key] for layer in per_layer] for key in per_layer[0]}
        out["strategies"][name]["n_relayed_keys"] = sum(lengths)
    return out


def summarize(rows, strategies):
    """Mean over questions, layers and heads of each block's mass, overall and by gold group."""
    def mean_mass(subset, name, key):
        vals = [sum(sum(h) / len(h) for h in r["strategies"][name][key]) / len(r["strategies"][name][key]) for r in subset]
        return sum(vals) / len(vals) if vals else None
    groups = sorted({r["gold_group"] for r in rows})
    summary = {"n": len(rows), "by_strategy": {}}
    for name in strategies:
        keys = [k for k in rows[0]["strategies"][name] if k.startswith(("mass_", "entropy_"))]
        children = [k for k in keys if k.startswith("mass_child")]
        entry = {key: mean_mass(rows, name, key) for key in keys}
        entry["n_relayed_keys"] = sum(r["strategies"][name]["n_relayed_keys"] for r in rows) / len(rows)
        entry["by_gold_group"] = {g: {key: mean_mass([r for r in rows if r["gold_group"] == g], name, key)
                                      for key in children} for g in groups}
        summary["by_strategy"][name] = entry
    summary["gold_group_counts"] = {g: sum(r["gold_group"] == g for r in rows) for g in groups}
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--template", default="v2_neutral_c", help="the model's frozen template (Qwen2.5: v2_neutral_c)")
    p.add_argument("--max_new_tokens", type=int, default=448, help="the model's frozen budget (Qwen2.5: 448)")
    p.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=list(STRATEGIES) + list(PRUNED_STRATEGIES))
    p.add_argument("--n_children", type=int, default=N_CHILDREN)
    p.add_argument("--first_qid", type=int, help="use exactly questions first_qid .. first_qid+n-1 (same set across K)")
    p.add_argument("--prune_percent", type=int, help="percent of prompt tokens the pruned strategies keep")
    p.add_argument("--selected_p", help="read the prune percent from this file (results/wave_a/selected_p.json)")
    p.add_argument("--log_root", default=str(LOG_ROOT), help="where the real arm's per-question logs are")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output_dir", default=os.path.join("results", "fanin_attention"))
    return p.parse_args(argv)


def build_pipe(model, tokenizer, plan, device):
    switches = resolve_switches("v2", {"d4_wording": plan.d4_wording})
    return RecursiveKVPipeline(model, tokenizer, fanin_config(plan, switches, 0, None), device=device)


def real_plan(model_name, template, max_new_tokens, n_children=N_CHILDREN):
    params = {"model": model_name, "dataset": "hotpotqa", "layout": "fanin", "relay": "cache", "arm": "real",
              "prompt_template": template, "max_new_tokens": max_new_tokens}
    if n_children != N_CHILDREN:
        params["n_children"] = n_children
    return make_plan(params)


def pick_rows(by_qid, n, first_qid=None):
    """The n questions to measure: the lowest n logged, or exactly first_qid .. first_qid+n-1."""
    if first_qid is None:
        return [by_qid[q] for q in sorted(by_qid)][:n]
    return [by_qid[q] for q in range(first_qid, first_qid + n) if q in by_qid]


def main(argv=None):
    args = parse_args(argv)
    if args.selected_p:
        with open(args.selected_p, encoding="utf-8") as f:
            args.prune_percent = json.load(f)["p"]
    plan = real_plan(args.model, args.template, args.max_new_tokens, args.n_children)
    log_path = condition_log_path(plan, 0, Path(args.log_root))
    # The log can hold a question more than once (the n=100 screen and the n=300 cell share it); the replay is exact,
    # so the rows agree; keep one per question.
    by_qid = {r["qid"]: r for r in read_log(log_path) if r.get("skip_reason") is None}
    logged = pick_rows(by_qid, args.n, args.first_qid)
    if len(logged) < args.n:
        raise RuntimeError(f"{log_path} has only {len(logged)} usable real-arm rows; run the fan-in cell first")
    from run import load_model
    model, tokenizer = load_model(args.model, args.device, attn_implementation="eager")
    pipe = build_pipe(model, tokenizer, plan, args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    tag = "" if args.n_children == N_CHILDREN and args.first_qid is None else f"_k{args.n_children}_q{args.first_qid or 0}"
    out_path = os.path.join(args.output_dir, f"{args.model.split('/')[-1]}_n{args.n}{tag}.jsonl")
    rows = []
    with open(out_path, "w", encoding="utf-8") as f:
        for row in logged:
            result = measure(pipe, row, args.strategies, args.n_children, args.prune_percent)
            f.write(json.dumps(result) + "\n")
            f.flush()
            rows.append(result)
            concat = result["strategies"].get("concat")
            if concat:
                c0 = sum(sum(h) / len(h) for h in concat["mass_child0"]) / len(concat["mass_child0"])
                c1 = sum(sum(h) / len(h) for h in concat["mass_child1"]) / len(concat["mass_child1"])
                print(f"  question {row['qid']} ({result['gold_group']}): concat mass child0 {c0:.3f}, child1 {c1:.3f}")
    summary = summarize(rows, args.strategies)
    summary.update(model=args.model, template=args.template, max_new_tokens=args.max_new_tokens, log=str(log_path),
                   n_children=args.n_children, prune_percent=args.prune_percent)
    with open(out_path.replace(".jsonl", ".summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for name, entry in summary["by_strategy"].items():
        masses = "  ".join(f"child{i} {entry[f'mass_child{i}']:.3f}" for i in range(args.n_children))
        print(f"{name:<22} {masses}  own {entry['mass_own']:.3f}  entropy keys {entry['entropy_keys']:.3f}  "
              f"children {entry['entropy_children']:.3f}")


if __name__ == "__main__":
    main()
