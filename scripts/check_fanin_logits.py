"""Does the merged fan-in cache give the aggregator the same next-token logits as the same stream as input ids?

NOT RUN YET. This loads the model and needs the GPU, so run it only when the GPU queue is idle.

  python scripts/check_fanin_logits.py                 # 20 test questions, Qwen2.5-7B-Instruct
  python scripts/check_fanin_logits.py --n 20 --output fanin_logits.json

Expected time on a 4090: about 5 minutes (about 1 minute to load the model, then about 10 s per question: both children
decode once, then three forward passes of about 2,000 tokens, about 0.3 s each). Needs no donor pool, and writes nothing
unless --output is given. The GPU time and the settings (v2_neutral_c, 448 tokens) match the fanin_qwen25_hotpot real arm.

For each question the two children are run ONCE, then the aggregator's logits are computed three ways on those same
children:
  (a) cache   the merged cache of the real arm (child 1's keys re-rotated), then the aggregator prompt on top of it;
  (b) stream  child 0's stream, child 1's stream and the aggregator prompt as ordinary input ids, one forward pass, no
              cache, no re-rotation: the token stream of the fanin_text_ids arm;
  (c) split   the same ids as (b), but the children's part first, then the aggregator prompt on the resulting cache.
              (b) against (c) is the numerical noise of splitting a forward pass in two. It is the floor for (a) against (b).
Printed per question: max absolute logit difference and top-1 agreement, at the first answer position (the last prompt
position) and over all the aggregator prompt positions, for a against b and for c against b.
How to read it: a against b clearly above c against b means the merged cache is not the stream (independent children, or the
shift). a against b at the level of c against b means the cache is the stream, and the gap in accuracy comes from the model
reading that stream, not from the merge.
"""
import os

# Before torch is imported anywhere (harness/determinism.py): cuBLAS reads this when the CUDA context is created.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "search"))

import torch  # noqa: E402

from harness.condition_plan import make_plan  # noqa: E402
from harness.condition_runner import load_model_once  # noqa: E402
from harness.determinism import enable_deterministic  # noqa: E402
from harness.fanin_runner import fanin_config, load_fanin_data  # noqa: E402
from hp_common import get_question_ids  # noqa: E402
from lakv.protocol import resolve_switches  # noqa: E402
from lakv.recursive_pipeline import RecursiveKVPipeline, split_passages  # noqa: E402


def forward_logits(pipe, ids, cache=None):
    """Logits of every position of `ids`, run after `cache` (a tuple of K/V per layer, or None). Returns (logits, cache)."""
    start = 0 if cache is None else int(cache[0][0].shape[2])
    positions = torch.arange(start, start + ids.shape[1], device=ids.device).unsqueeze(0)
    mask = torch.ones((1, start + ids.shape[1]), dtype=torch.long, device=ids.device)
    dynamic = None if cache is None else pipe._to_dynamic_cache(cache)
    with torch.no_grad():
        out = pipe.model(input_ids=ids, past_key_values=dynamic, position_ids=positions, attention_mask=mask,
                         use_cache=True)
    return out.logits[0].float(), pipe._to_tuple(out.past_key_values)


def compare(first, second):
    """Max absolute logit difference and top-1 agreement, at the last position and over all positions."""
    diff = (first - second).abs()
    agree = first.argmax(dim=-1) == second.argmax(dim=-1)
    return {"last_max_abs_diff": float(diff[-1].max()), "last_top1_agree": bool(agree[-1]),
            "all_max_abs_diff": float(diff.max()), "all_top1_agree": float(agree.float().mean())}


def check_question(pipe, question, passages):
    turns = [pipe._run_child_v2(question, group) for group in split_passages(passages, 2)]
    merged = pipe.merge_child_kv([turn.kv for turn in turns], rope_theta=pipe._get_rope_theta())
    children = [{"prompt_ids": t.prompt_ids, "gen_ids": t.gen_ids} for t in turns]
    whole, prompt = pipe.stream_ids(question, children)
    n_prompt = prompt.shape[1]
    child_part = whole[:, :whole.shape[1] - n_prompt]

    cache_logits, _ = forward_logits(pipe, prompt, merged)                       # (a)
    stream_logits, _ = forward_logits(pipe, whole)                               # (b)
    _, child_cache = forward_logits(pipe, child_part)                            # (c), first part
    split_logits, _ = forward_logits(pipe, prompt, child_cache)                  # (c), second part
    stream_logits = stream_logits[-n_prompt:]
    return {"stream_len": int(whole.shape[1]), "merged_cache_len": int(merged[0][0].shape[2]),
            "cache_vs_stream": compare(cache_logits, stream_logits), "split_vs_stream": compare(split_logits, stream_logits)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--n", type=int, default=20, help="the first n test questions")
    parser.add_argument("--max_new_tokens", type=int, default=448)
    parser.add_argument("--prompt_template", default="v2_neutral_c")
    parser.add_argument("--output", default=None, help="write the per-question numbers here as JSON")
    args = parser.parse_args()

    enable_deterministic()
    params = {"model": args.model, "dataset": "hotpotqa", "layout": "fanin", "relay": "cache", "arm": "real",
              "prompt_template": args.prompt_template, "max_new_tokens": args.max_new_tokens, "few_shot": 0}
    plan = make_plan(params)
    switches = resolve_switches("v2", {"d4_wording": plan.d4_wording})
    model, tokenizer = load_model_once(args.model)
    pipe = RecursiveKVPipeline(model, tokenizer, fanin_config(plan, switches, 0, None), device="cuda")
    data = load_fanin_data()

    rows = []
    print(f"{'qid':>5} {'stream':>7} | {'cache vs stream':^38} | {'split vs stream (noise floor)':^38}")
    print(f"{'':>5} {'tokens':>7} | {'last diff':>10} {'last top1':>10} {'all diff':>9} {'all top1':>7} | "
          f"{'last diff':>10} {'last top1':>10} {'all diff':>9} {'all top1':>7}")
    for qid in get_question_ids("hotpot", "test")[:args.n]:
        row = {"qid": qid, **check_question(pipe, data[qid]["question"], data[qid]["passages"])}
        rows.append(row)
        a, c = row["cache_vs_stream"], row["split_vs_stream"]
        print(f"{qid:>5} {row['stream_len']:>7} | {a['last_max_abs_diff']:>10.3f} {str(a['last_top1_agree']):>10} "
              f"{a['all_max_abs_diff']:>9.3f} {a['all_top1_agree']:>7.3f} | {c['last_max_abs_diff']:>10.3f} "
              f"{str(c['last_top1_agree']):>10} {c['all_max_abs_diff']:>9.3f} {c['all_top1_agree']:>7.3f}")

    for name in ("cache_vs_stream", "split_vs_stream"):
        last = [r[name]["last_max_abs_diff"] for r in rows]
        agree = [r[name]["last_top1_agree"] for r in rows]
        print(f"{name}: mean last-position max diff {sum(last) / len(last):.3f}, worst {max(last):.3f}, "
              f"top-1 agrees at the first answer position in {sum(agree)} of {len(agree)} questions")
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=1)


if __name__ == "__main__":
    main()
