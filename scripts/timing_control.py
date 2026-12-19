"""Controlled timing of cache relay vs text relay on the same questions (PLAN_JAN4 row 5b; RESULTS_LOG R-011).

Why: R-011 shows the cache arm gives the same answers as re-reading the same stream as text (B1) while its receivers
prefill 17-22x fewer tokens. The latencies logged by the matrix are NOT a fair comparison: the arms ran one after the
other (hours apart), on a GPU nobody checked was idle, and their means are far from their medians. This script times
the arms fairly:
  - one model load, one pipeline per arm, built exactly as the matrix builds them (harness/condition_runner.py);
  - the arms run question by question, interleaved, with the order rotated every question (no arm always goes first);
  - torch.cuda.synchronize() before and after every timed question, so the time covers the GPU work;
  - warm-up questions first, not recorded;
  - per question and arm: wall time, per-hop latency, receiver prefill tokens, relayed cache lengths, peak GPU memory,
    score.

Arms (frozen settings, as in the matrix):
  real          the cache relay (A_nopass), cache settings
  b1_text       the same token stream re-read as text (content_matched), cache settings
  message_text  the older message-style text relay (sender's reasoning only), text settings

Run it on an otherwise idle GPU (nothing else running, ideally a fresh process):
  python scripts/timing_control.py --model Qwen/Qwen2.5-7B-Instruct --n 50
Writes results/timing/<model>_<dataset>_n<N>.jsonl (one row per question and arm) and .summary.json.
"""
import argparse
import gc
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "search"))

from harness import condition_runner as runner  # noqa: E402
from harness.condition_plan import make_plan  # noqa: E402
from lakv.protocol import resolve_switches  # noqa: E402

ARMS = ("real", "b1_text", "message_text")
PAIRS = (("real", "b1_text"), ("real", "message_text"))


def arm_params(arm: str, base: Dict[str, object], cache_settings: Dict[str, object],
               text_settings: Dict[str, object]) -> Dict[str, object]:
    """The matrix params of one timing arm (see the module docstring)."""
    params = dict(base, layout="chain", arm="real")
    if arm == "real":
        params.update(cache_settings, relay="cache")
    elif arm == "b1_text":
        params.update(cache_settings, relay="text", content_matched=True)
    elif arm == "message_text":
        params.update(text_settings, relay="text")
    else:
        raise ValueError(f"unknown timing arm {arm!r} (have {ARMS})")
    return params


def rotated(arms: Sequence[str], position: int) -> List[str]:
    """The arm order for the question at `position`: rotated by one every question."""
    k = position % len(arms)
    return list(arms[k:]) + list(arms[:k])


class ArmRunner:
    """One arm's pipeline, built once, run one question at a time (the same steps as condition_runner.run_plan)."""

    def __init__(self, arm: str, params: Dict[str, object], context, seed: int):
        self.arm, self.params, self.context, self.seed = arm, params, context, seed
        self.plan = make_plan(params)
        if self.plan.needs_donor_pool:
            raise ValueError(f"timing arm {arm!r} needs a donor pool; only no-donor arms are timed")
        switches = resolve_switches("v2", {"d4_wording": self.plan.d4_wording, "b1": self.plan.b1})
        self.evaluator = runner.FixedBudgetEvaluator(context.model, context.tokenizer, context.device, switches,
                                                     self.plan.max_new_tokens, context.pool_kind, self.plan.thinking)
        self.evaluator._audit_donor_seed = seed
        self.pipe, _kind = self.evaluator._build_pipeline(self.plan.config_name, None, dataset=self.plan.dataset,
                                                          greedy=True, donor_sources={})
        self.recorder = runner.install_hop_recorder(self.pipe)

    def run(self, qid: int) -> dict:
        return runner.run_question(self.evaluator, self.pipe, self.recorder, self.plan, self.context, qid,
                                   self.seed, {}, {})


def receiver_prefill_tokens(row: dict) -> int:
    """Tokens the receivers (every agent after the first) feed through the model themselves."""
    return sum(len(agent.get("prompt_ids") or []) for agent in row.get("agents", [])[1:])


def generated_tokens(row: dict) -> List[Optional[int]]:
    """Tokens each agent generated (None where the pipeline does not record them). Splits wall time into decode and
    prefill: two arms with the same prefill can still differ in how much they generate (RESULTS_LOG R-018)."""
    return [agent.get("gen_tokens") for agent in row.get("agents", [])]


def relay_bytes_per_token(config) -> int:
    """Bytes one relayed token's cache takes in bf16: K and V, every layer, every KV head (R-090 payload column)."""
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
    return 2 * config.num_hidden_layers * kv_heads * head_dim * 2


def relay_kv_bytes(relay_cache_lens, bytes_per_token: int) -> Optional[int]:
    """Total cache bytes handed to the receivers of one question (every hop's relayed cache, as sent in full)."""
    lens = [n for n in (relay_cache_lens or []) if n]
    return sum(lens) * bytes_per_token if lens else None


def _sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def time_arms(runners: Dict[str, ArmRunner], question_ids: Sequence[int], warmup_ids: Sequence[int],
              device: str, clock: Callable[[], float] = time.perf_counter, free_between: bool = False) -> List[dict]:
    """Warm up every arm, then time every question in every arm, interleaved with a rotating order.

    free_between (R-090): before each timed question (outside the timed window) collect garbage and empty the CUDA
    allocator cache, so three resident pipelines cannot push reserved memory past the card and spill into shared system
    memory (the R-047 artifact; the likely cause of R-018's slow same-content-text hops, which a 7 Dec profile of
    question 13 alone did not reproduce with determinism on or off). Peak reserved memory is recorded per row."""
    arms = list(runners)
    for qid in warmup_ids:
        for arm in arms:
            runners[arm].run(qid)
    out = []
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    for position, qid in enumerate(question_ids):
        for order, arm in enumerate(rotated(arms, position)):
            if free_between:
                gc.collect()
                if use_cuda:
                    torch.cuda.empty_cache()
            if use_cuda:
                torch.cuda.reset_peak_memory_stats()
            _sync(device)
            started = clock()
            row = runners[arm].run(qid)
            _sync(device)
            elapsed = clock() - started
            out.append({"qid": qid, "arm": arm, "order": order, "score": row.get("score"),
                        "skip_reason": row.get("skip_reason"), "wall_s": elapsed,
                        "hop_latencies_s": row.get("hop_latencies_s"),
                        "receiver_prefill_tokens": receiver_prefill_tokens(row),
                        "generated_tokens": generated_tokens(row),
                        "relay_cache_lens": row.get("relay_cache_lens"),
                        "peak_mem_mb": (torch.cuda.max_memory_allocated() / 2**20) if use_cuda else None,
                        "peak_reserved_mb": (torch.cuda.max_memory_reserved() / 2**20) if use_cuda else None,
                        "predicted": row.get("predicted")})
    return out


def bootstrap_mean_ci(values: Sequence[float], n_boot: int = 10000, seed: int = 0, alpha: float = 0.05) -> Dict:
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {"mean": sum(values) / n, "low": means[int(alpha / 2 * n_boot)],
            "high": means[int((1 - alpha / 2) * n_boot) - 1]}


def _mean_generated(by_qid: Dict[int, dict], shared: Sequence[int]) -> Optional[float]:
    """Mean total generated tokens per question over the agents that record them; None if no row records them."""
    totals = []
    for q in shared:
        counts = [c for c in (by_qid[q].get("generated_tokens") or []) if c is not None]
        if counts:
            totals.append(sum(counts))
    return statistics.mean(totals) if totals else None


def summarize(rows: Sequence[dict], n_boot: int = 10000) -> dict:
    """Per arm: accuracy, wall time (mean, median, p90), final-hop latency, prefill tokens, peak memory.
    Per pair: the paired wall-time difference (first minus second) with a bootstrap CI, and how often the first
    arm was faster. Only questions every arm scored are used."""
    by_arm: Dict[str, Dict[int, dict]] = {}
    for row in rows:
        by_arm.setdefault(row["arm"], {})[row["qid"]] = row
    shared = sorted(set.intersection(*(set(q for q, r in d.items() if r["skip_reason"] is None)
                                       for d in by_arm.values())))
    out = {"n_questions": len(shared), "arms": {}, "pairs": {}}
    for arm, d in by_arm.items():
        walls = [d[q]["wall_s"] for q in shared]
        finals = [d[q]["hop_latencies_s"][-1] for q in shared if d[q]["hop_latencies_s"]]
        mems = [d[q]["peak_mem_mb"] for q in shared if d[q]["peak_mem_mb"] is not None]
        out["arms"][arm] = {
            "accuracy": 100.0 * sum(d[q]["score"] or 0 for q in shared) / len(shared) if shared else None,
            "wall_mean_s": statistics.mean(walls) if walls else None,
            "wall_median_s": statistics.median(walls) if walls else None,
            "wall_p90_s": sorted(walls)[int(0.9 * (len(walls) - 1))] if walls else None,
            "final_hop_mean_s": statistics.mean(finals) if finals else None,
            "receiver_prefill_tokens_mean": statistics.mean(d[q]["receiver_prefill_tokens"] for q in shared)
            if shared else None,
            "peak_mem_mb_mean": statistics.mean(mems) if mems else None,
            "generated_tokens_mean": _mean_generated(d, shared),
        }
    for a, b in PAIRS:
        if a in by_arm and b in by_arm and shared:
            diffs = [by_arm[a][q]["wall_s"] - by_arm[b][q]["wall_s"] for q in shared]
            same = sum(1 for q in shared if (by_arm[a][q]["predicted"] or "").strip()
                       == (by_arm[b][q]["predicted"] or "").strip())
            out["pairs"][f"{a}_minus_{b}"] = {
                "wall_diff_s": bootstrap_mean_ci(diffs, n_boot=n_boot),
                "wall_diff_median_s": statistics.median(diffs),
                "first_faster": sum(1 for x in diffs if x < 0), "identical_answers": same, "n": len(shared)}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", default="hotpotqa")
    parser.add_argument("--n", type=int, default=50, help="first n test questions (the same ones every cell uses)")
    parser.add_argument("--warmup", type=int, default=2, help="warm-up questions per arm, taken after the timed ones")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", default=os.path.join("results", "timing"))
    parser.add_argument("--no_deterministic", action="store_true",
                        help="R-090: skip enable_deterministic(), to test whether deterministic kernels cause the slow "
                             "same-content-text path on long inputs seen in R-018. Output files get a _nodet suffix.")
    parser.add_argument("--free_between", action="store_true",
                        help="R-090: empty the CUDA allocator cache before every timed question (untimed) and record "
                             "peak reserved memory, so no run spills into shared memory. Output files get a _free suffix.")
    args = parser.parse_args()

    from harness.determinism import enable_deterministic
    from hp_common import get_question_ids, load_frozen

    def clean(settings):
        return {k: v for k, v in settings.items() if not k.startswith("_")}

    cache_settings = clean(load_frozen(args.model, "cache"))
    text_settings = clean(load_frozen(args.model, "text"))
    base = {"model": args.model, "dataset": args.dataset}
    question_ids = get_question_ids(args.dataset, "test")[:args.n]
    warmup_ids = get_question_ids(args.dataset, "test")[args.n:args.n + args.warmup]

    if not args.no_deterministic:
        enable_deterministic()   # as in every matrix cell, so the timing matches what the matrix ran
    model, tokenizer = runner.load_model_once(args.model)
    kv_bytes_per_token = relay_bytes_per_token(model.config)
    context = runner.RunContext(model=model, tokenizer=tokenizer, data=runner.load_data(args.dataset),
                                pool_kind=runner.donor_pool_kind())
    runners = {arm: ArmRunner(arm, arm_params(arm, base, cache_settings, text_settings), context, args.seed)
               for arm in args.arms}
    rows = time_arms(runners, question_ids, warmup_ids, context.device, free_between=args.free_between)
    for row in rows:
        row["relay_kv_bytes"] = relay_kv_bytes(row.get("relay_cache_lens"), kv_bytes_per_token)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = (f"{args.model.split('/')[-1]}_{args.dataset}_n{args.n}" + ("_nodet" if args.no_deterministic else "")
            + ("_free" if args.free_between else ""))
    with open(out_dir / f"{stem}.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    summary = summarize(rows)
    # arms_run, not arms: "arms" holds the per-arm results (it was overwritten here before 7 Dec; RESULTS_LOG R-018)
    summary.update(model=args.model, dataset=args.dataset, arms_run=args.arms, warmup=args.warmup,
                   deterministic=not args.no_deterministic, free_between=args.free_between,
                   kv_bytes_per_token=kv_bytes_per_token,
                   max_peak_reserved_mb=max((r["peak_reserved_mb"] or 0) for r in rows) if rows else None,
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    with open(out_dir / f"{stem}.summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
