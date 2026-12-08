"""E1 (docs/plans/EXPERIMENT_LIST_DEC7.md; RESULTS_LOG R-018): why does the b1_text arm take 44-60 s for one hop on long inputs?

In the controlled timing, the b1 final hop takes 0.3-0.8 s up to a verifier cache of about 2,300 tokens, then 13-60 s on the
longest questions (Qwen2.5 qids 7, 13, 44, 46; Mistral also 47). Prefilling about 3,600 tokens should take well under 1 s on a
4090, so something else is going on. Candidates: a slow attention kernel chosen for long inputs, deterministic mode forcing a
slow kernel, or a code path that re-runs the prompt at every decode step.

What this script does, for each question and each setting of deterministic mode (on, then off):
  - runs the arm once untimed (warm-up), then once timed per hop (the pipeline's own hop latencies plus wall time);
  - runs it once more under torch.profiler and prints the 25 most expensive CUDA ops and how many times the model's
    forward ran (a count far above the generated tokens means the prompt is re-run per step);
  - writes everything to results/timing/profile_<model>_<arm>.json.

  python scripts/profile_slow_hop.py --model Qwen/Qwen2.5-7B-Instruct --qids 13 2 --arm b1_text
  (qid 2 is a short control question: same arm, fast in R-018.)

Run it on an idle GPU. It takes a few minutes per question.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "search"))
sys.path.insert(0, HERE)

import timing_control as tc  # noqa: E402
from harness import condition_runner as runner  # noqa: E402


def count_forward_calls(model):
    """Wrap model.forward to count calls. Returns (counter dict, undo function)."""
    counter = {"calls": 0, "tokens_in": []}
    original = model.forward

    def counted(*args, **kwargs):
        counter["calls"] += 1
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        counter["tokens_in"].append(int(ids.shape[-1]) if ids is not None else None)
        return original(*args, **kwargs)

    model.forward = counted

    def undo():
        model.forward = original
    return counter, undo


def summarize_forward_calls(counter):
    """Number of forward calls, and how many fed more than one token (prefills) and how many tokens in total."""
    sizes = [s for s in counter["tokens_in"] if s is not None]
    return {"forward_calls": counter["calls"], "multi_token_calls": sum(1 for s in sizes if s > 1),
            "tokens_fed_total": sum(sizes), "largest_call": max(sizes) if sizes else None}


def profile_once(arm_runner, qid, device, top=25):
    from torch.profiler import ProfilerActivity, profile
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
    with profile(activities=activities, record_shapes=False) as prof:
        arm_runner.run(qid)
        tc._sync(device)
    sort_key = "cuda_time_total" if torch.cuda.is_available() else "cpu_time_total"
    table = prof.key_averages().table(sort_by=sort_key, row_limit=top)
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", default="hotpotqa")
    parser.add_argument("--qids", type=int, nargs="+", default=[13, 2])
    parser.add_argument("--arm", default="b1_text", choices=list(tc.ARMS))
    parser.add_argument("--no_profiler", action="store_true", help="time and count only (faster)")
    parser.add_argument("--output_dir", default=os.path.join("results", "timing"))
    args = parser.parse_args()

    from harness.determinism import enable_deterministic
    from hp_common import load_frozen

    def clean(settings):
        return {k: v for k, v in settings.items() if not k.startswith("_")}

    enable_deterministic()
    model, tokenizer = runner.load_model_once(args.model)
    print(f"attention implementation: {getattr(model.config, '_attn_implementation', None)}")
    context = runner.RunContext(model=model, tokenizer=tokenizer, data=runner.load_data(args.dataset),
                                pool_kind=runner.donor_pool_kind())
    params = tc.arm_params(args.arm, {"model": args.model, "dataset": args.dataset},
                           clean(load_frozen(args.model, "cache")), clean(load_frozen(args.model, "text")))
    arm_runner = tc.ArmRunner(args.arm, params, context, 0)

    report = {"model": args.model, "arm": args.arm,
              "attn_implementation": getattr(model.config, "_attn_implementation", None), "runs": []}
    for deterministic in (True, False):
        torch.use_deterministic_algorithms(deterministic, warn_only=True)
        for qid in args.qids:
            arm_runner.run(qid)   # warm-up
            counter, undo = count_forward_calls(model)
            tc._sync(context.device)
            started = time.perf_counter()
            row = arm_runner.run(qid)
            tc._sync(context.device)
            wall = time.perf_counter() - started
            undo()
            entry = {"qid": qid, "deterministic": deterministic, "wall_s": wall,
                     "hop_latencies_s": row.get("hop_latencies_s"),
                     "receiver_prefill_tokens": tc.receiver_prefill_tokens(row),
                     "generated_tokens": tc.generated_tokens(row), **summarize_forward_calls(counter)}
            print(json.dumps(entry))
            if not args.no_profiler:
                entry["profile_top_ops"] = profile_once(arm_runner, qid, context.device)
                print(entry["profile_top_ops"])
            report["runs"].append(entry)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"profile_{args.model.split('/')[-1]}_{args.arm}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
