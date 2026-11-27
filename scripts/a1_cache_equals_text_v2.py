"""Gate A1, v2 variant (docs/PROTOCOL_V2.md section 4): cache = text on the stream the D3 fix produces.

Same question and same frozen thresholds as scripts/a1_cache_equals_text.py, which is imported, not edited: its
DECISIVE_MARGIN_LOGITS, MIN_TOP1_AGREEMENT_DECISIVE, MAX_MEAN_KL_NATS, the forward-call spy, the hop recorder and
the two teacher-forced computations are used as they are. What differs is the stream:

  - every relayed sender turn ends with its stop token (a capped turn gets its last token and one stop token);
  - a later prompt has no second BOS when a cache or earlier text precedes it (matters for Mistral).

The cache arm is the pipeline with --fix_d3. The text arm gets the same stream as token ids: prompt + generated ids
+ stop token for every earlier turn, then its own prompt (BOS removed), generated with model.generate().

Pass criteria (declared in docs/PROTOCOL_V2.md before any run): zero continuity problems, zero length mismatches,
every question's mean KL <= MAX_MEAN_KL_NATS, decisive top-1 agreement >= MIN_TOP1_AGREEMENT_DECISIVE on every
question. Answer agreement is REPORTED, not gated, next to the sdpa-vs-eager noise floor if you pass the summary of a
scripts/a1_noise_floor.py run with --noise_floor_dir. On an fp32 model a value below 1.0 adds a warning.

Writes under --output_dir/a1v2_<timestamp>/: meta.json, rows.jsonl, contexts.txt, summary.json.

No weights, no GPU:
  python scripts/a1_cache_equals_text_v2.py --dry_run --model Qwen/Qwen2.5-3B-Instruct --dtype float32
GPU (run by the user):
  python scripts/a1_cache_equals_text_v2.py --model Qwen/Qwen2.5-3B-Instruct --dtype float32 --n 50
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import a1_cache_equals_text as a1  # noqa: E402  (the frozen v1 script, imported unchanged)
from harness.a1_checks import (  # noqa: E402
    check_forward_call,
    first_divergence,
    kv_difference,
    logit_agreement,
    pooled_top1,
)
from harness.a1_v2 import gate_verdict_v2, relayed_stream  # noqa: E402
from lakv.evaluator import Evaluator, score_sample  # noqa: E402
from lakv.protocol import (  # noqa: E402
    ProtocolSwitches,
    add_protocol_arguments,
    describe_switches,
    relayed_turn_ids,
    strip_leading_bos,
    switches_from_args,
)
from lakv.run_metadata import git_info, library_versions  # noqa: E402

# The frozen thresholds, taken from the v1 script so there is one copy of each number.
DECISIVE_MARGIN_LOGITS = a1.DECISIVE_MARGIN_LOGITS
MIN_TOP1_AGREEMENT_DECISIVE = a1.MIN_TOP1_AGREEMENT_DECISIVE
MAX_MEAN_KL_NATS = a1.MAX_MEAN_KL_NATS
N_CONTEXT_EXAMPLES = a1.N_CONTEXT_EXAMPLES

PASS_RULE_V2 = {
    "decisive_margin_logits": DECISIVE_MARGIN_LOGITS,
    "min_top1_agreement_decisive": MIN_TOP1_AGREEMENT_DECISIVE,
    "max_mean_kl_nats": MAX_MEAN_KL_NATS,
    "max_continuity_problems": 0,
    "max_length_problems": 0,
    "answer_agreement": "reported, not gated (docs/PROTOCOL_V2.md section 4)",
}


def stop_id_of(pipe) -> int:
    return pipe.tokenizer.eos_token_id


def bos_id_of(pipe) -> Optional[int]:
    return getattr(pipe.tokenizer, "bos_token_id", None)


# ── recording the cache arm ─────────────────────────────────────────────────


def run_cache_arm(pipe, recorder, spy, question: str):
    """One run of the D3 pipeline; returns (result, hop records, seconds)."""
    recorder.reset()
    spy.calls = []
    spy.active = True
    started = time.perf_counter()
    result = pipe.run(question)
    seconds = time.perf_counter() - started
    spy.active = False
    return result, recorder.hops, seconds


def compare_receiver_hop_v2(pipe, hops: List[dict], hop_idx: int, device) -> dict:
    """Cache vs text for one receiver hop on the D3 stream: length, K/V, teacher-forced logits."""
    hop = hops[hop_idx]
    stream = relayed_stream(hops, hop_idx, pipe._eos_ids, stop_id_of(pipe))
    token_ids = hop["prompt_ids"] + hop["gen_ids"]

    result = {
        "hop": hop_idx,
        "stream_len": len(stream),
        "injected_len": hop["injected_len"],
        "length_ok": len(stream) == hop["injected_len"],
        "position_offset": hop["position_offset"],
        "hidden_positions_used": hop["hidden_positions_used"],
    }
    if not result["length_ok"]:
        return result

    cache_logits = a1.logits_on_top_of_cache(pipe.model, hop["injected_kv"], token_ids, device)
    text_logits, text_prefix_kv = a1.logits_and_cache_from_text(pipe.model, stream, token_ids, device)
    result["logits"] = logit_agreement(cache_logits, text_logits, decisive_margin=DECISIVE_MARGIN_LOGITS)
    result["kv"] = kv_difference(hop["injected_kv"], text_prefix_kv)
    return result


# ── the free-running text chain on the D3 stream ────────────────────────────


def run_text_chain_v2(pipe, question: str, max_new_tokens: Optional[int]) -> List[dict]:
    """Each receiver gets the earlier turns as token ids (with stop tokens), then its own prompt without a BOS."""
    hops: List[dict] = []
    bos_id = bos_id_of(pipe)
    for agent_idx in range(pipe.config.n_agents):
        prompt_ids = pipe._agent_input_ids(question, agent_idx)[0].tolist()
        stream: List[int] = []
        for earlier in hops:
            stream.extend(relayed_turn_ids(earlier["prompt_ids"], earlier["gen_ids"], pipe._eos_ids, stop_id_of(pipe)))
        if len(stream) > 0:
            prompt_ids = strip_leading_bos(prompt_ids, bos_id)

        is_last = agent_idx == pipe.config.n_agents - 1
        if max_new_tokens is not None:
            budget = max_new_tokens
        elif is_last:
            budget = pipe.config.final_max_new_tokens
        else:
            budget = pipe.config.intermediate_max_new_tokens

        ids = torch.tensor([stream + prompt_ids], device=pipe.device)
        with torch.no_grad():
            out = pipe.model.generate(input_ids=ids, max_new_tokens=budget, **pipe.config.generation_kwargs)
        gen_ids = out[0, ids.shape[1]:].tolist()
        hops.append({"prompt_ids": prompt_ids, "gen_ids": gen_ids,
                     "text": pipe.tokenizer.decode(gen_ids, skip_special_tokens=True)})
    return hops


# ── one question ────────────────────────────────────────────────────────────


def run_one_question_v2(pipe, recorder, spy, sample, dataset, max_new_tokens, device) -> dict:
    question = sample["question"]
    gold = sample["answer"]

    cache_result, cache_hops, cache_seconds = run_cache_arm(pipe, recorder, spy, question)

    continuity_problems = []
    for call_idx, call in enumerate(spy.calls):
        for problem in check_forward_call(call):
            continuity_problems.append(f"call {call_idx}: {problem}")

    hop_comparisons = []
    for hop_idx in range(1, len(cache_hops)):
        hop_comparisons.append(compare_receiver_hop_v2(pipe, cache_hops, hop_idx, device))

    started = time.perf_counter()
    text_hops = run_text_chain_v2(pipe, question, max_new_tokens)
    text_seconds = time.perf_counter() - started

    cache_answer = cache_result.answer
    text_answer = text_hops[-1]["text"]
    cache_pred, cache_ok, cache_f1 = score_sample(dataset, cache_answer, gold)
    text_pred, text_ok, text_f1 = score_sample(dataset, text_answer, gold)

    intermediate_divergence = []
    for hop_idx in range(len(cache_hops) - 1):
        intermediate_divergence.append(first_divergence(cache_hops[hop_idx]["gen_ids"], text_hops[hop_idx]["gen_ids"]))

    top1_values = [c["logits"]["top1_agree_decisive"] for c in hop_comparisons if "logits" in c]
    n_offset_or_mask = sum(1 for c in hop_comparisons if c["position_offset"] != 0 or c["hidden_positions_used"])
    d3_log = list(pipe.last_run_d3_log)

    tok = pipe.tokenizer
    return {
        "gold": gold,
        "agent_prompts": [tok.decode(h["prompt_ids"]) for h in cache_hops],
        "d3": d3_log,
        "n_capped_hops": sum(1 for entry in d3_log if entry["capped"]),
        "cache_arm": {"hop_outputs": [h["text"] for h in cache_hops], "answer": cache_answer, "pred": cache_pred,
                      "correct": int(bool(cache_ok)), "f1": cache_f1, "seconds": cache_seconds},
        "text_arm": {"hop_outputs": [h["text"] for h in text_hops], "answer": text_answer, "pred": text_pred,
                     "correct": int(bool(text_ok)), "f1": text_f1, "seconds": text_seconds},
        "same_raw_answer": cache_answer == text_answer,
        "same_parsed_answer": cache_pred == text_pred,
        "intermediate_first_divergence": intermediate_divergence,
        "hop_comparisons": hop_comparisons,
        "top1_agree_min": min(top1_values) if top1_values else 0.0,
        "n_forward_calls": len(spy.calls),
        "continuity_problems": continuity_problems[:20],
        "n_continuity_problems": len(continuity_problems) + n_offset_or_mask,
        "n_length_problems": sum(1 for c in hop_comparisons if not c["length_ok"]),
        "_cache_hops": cache_hops,
    }


def decoded_context_block_v2(pipe, hops: List[dict], idx: int) -> str:
    """Full decoded context each receiver saw on the D3 stream, special tokens kept."""
    tok = pipe.tokenizer
    lines = [f"===== question idx {idx} ====="]
    for hop_idx in range(1, len(hops)):
        stream = relayed_stream(hops, hop_idx, pipe._eos_ids, stop_id_of(pipe))
        lines.append(f"----- receiver hop {hop_idx}: relayed cache ({len(stream)} tokens) -----")
        lines.append(tok.decode(stream))
        lines.append(f"----- receiver hop {hop_idx}: own prompt ({len(hops[hop_idx]['prompt_ids'])} tokens) -----")
        lines.append(tok.decode(hops[hop_idx]["prompt_ids"]))
    lines.append("")
    return "\n".join(lines)


# ── summary (computed from the rows only) ───────────────────────────────────


def summarize_v2(rows: List[dict], model_is_fp32: bool, noise_floor_summary: Optional[dict] = None) -> dict:
    verdict = gate_verdict_v2(rows, MIN_TOP1_AGREEMENT_DECISIVE, MAX_MEAN_KL_NATS, model_is_fp32, noise_floor_summary)
    n = len(rows)
    return {
        "verdict": verdict,
        "pass_rule": PASS_RULE_V2,
        "top1_agreement": pooled_top1(rows),
        "n_capped_hops": sum(row["n_capped_hops"] for row in rows),
        "n_relayed_hops": sum(len(row["d3"]) for row in rows),
        "cache_arm_accuracy": sum(r["cache_arm"]["correct"] for r in rows) / max(n, 1),
        "text_arm_accuracy": sum(r["text_arm"]["correct"] for r in rows) / max(n, 1),
        "n_score_disagreements": sum(1 for r in rows if r["cache_arm"]["correct"] != r["text_arm"]["correct"]),
    }


# ── dry run ─────────────────────────────────────────────────────────────────


def describe_receiver_prompts(pipe, question: str) -> List[dict]:
    """For each receiver hop: prompt length, whether it starts with BOS before and after the D3 rule."""
    bos_id = bos_id_of(pipe)
    rows = []
    for agent_idx in range(1, pipe.config.n_agents):
        ids = pipe._agent_input_ids(question, agent_idx)[0].tolist()
        starts_with_bos = bos_id is not None and len(ids) > 0 and ids[0] == bos_id
        rows.append({"hop": agent_idx, "prompt_tokens": len(ids), "starts_with_bos": starts_with_bos,
                     "tokens_after_d3_rule": len(strip_leading_bos(ids, bos_id))})
    return rows


def dry_run_v2(args, switches: ProtocolSwitches) -> None:
    """Settings, the declared pass rule, the D3 stream rule, a memory estimate and the prompts. No weights."""
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from harness.memory import a1_peak_estimate, a1_worst_case_lengths, qwen2_param_count
    from harness.relay_scripts import abbreviate_passages, agent_prompt_texts, stub_model
    from run import load_dataset_samples

    tok = AutoTokenizer.from_pretrained(args.model)
    cfg = AutoConfig.from_pretrained(args.model)
    eos = GenerationConfig.from_pretrained(args.model).eos_token_id
    evaluator = Evaluator(stub_model(cfg.num_hidden_layers, eos), tok, device="cpu", switches=switches)
    pipe, _kind = evaluator._build_pipeline(args.config, None, dataset=args.dataset, greedy=True)
    budget = args.max_new_tokens or pipe.config.intermediate_max_new_tokens

    samples = load_dataset_samples(args.dataset, "validation", n=args.start + args.n)[args.start:]
    hop0_max = 0
    receiver_max = 0
    for sample in samples:
        prompts = agent_prompt_texts(pipe, sample["question"])
        hop0_max = max(hop0_max, len(tok(prompts[0], add_special_tokens=False)["input_ids"]))
        for text in prompts[1:]:
            receiver_max = max(receiver_max, len(tok(text, add_special_tokens=False)["input_ids"]))
    # D3 adds at most 2 tokens per relayed turn (last token + stop token), which the memory estimate ignores.
    lengths = a1_worst_case_lengths(hop0_max, receiver_max, budget, pipe.config.n_agents)

    head_dim = cfg.hidden_size // cfg.num_attention_heads
    n_params = qwen2_param_count(cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads,
                                 cfg.num_key_value_heads, cfg.intermediate_size, cfg.vocab_size,
                                 bool(getattr(cfg, "tie_word_embeddings", False)))
    bytes_per_value = 4 if args.dtype == "float32" else 2
    estimate = a1_peak_estimate(n_params, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads,
                                head_dim, cfg.intermediate_size, cfg.vocab_size, bytes_per_value,
                                lengths["max_seq"], lengths["max_receiver_tokens"])

    print(f"A1 v2 variant | model {args.model}; dtype {args.dtype}; config {args.config}; questions "
          f"{args.start}..{args.start + args.n - 1}; repetition_penalty {args.repetition_penalty}; "
          f"token budget per hop {budget}")
    print(f"protocol switches on: {switches.enabled()}")
    print(f"pass rule (frozen thresholds of scripts/a1_cache_equals_text.py): {json.dumps(PASS_RULE_V2)}")
    print(f"tokenizer: bos_token_id={tok.bos_token_id}, eos_token_id={tok.eos_token_id} (the stop token D3 appends); "
          f"model stop ids {pipe._eos_ids}")
    print(f"longest hop-0 prompt {hop0_max} tokens, longest receiver prompt {receiver_max}; worst case "
          f"(every hop uses its full budget): sequence {lengths['max_seq']}, receiver tokens "
          f"{lengths['max_receiver_tokens']}")
    print("peak memory estimate (GB, arithmetic): " + ", ".join(f"{k} {v:.2f}" for k, v in estimate.items()))
    for idx, sample in enumerate(samples[:N_CONTEXT_EXAMPLES]):
        print(f"===== question {args.start + idx} | gold: {sample['answer']!r} =====")
        print(f"receiver prompts before/after the D3 BOS rule: {describe_receiver_prompts(pipe, sample['question'])}")
        for agent_idx, text in enumerate(agent_prompt_texts(pipe, sample["question"])):
            print(f"--- agent {agent_idx} prompt ---")
            print(abbreviate_passages(text))


# ── main ────────────────────────────────────────────────────────────────────


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--dataset", default="hotpotqa", choices=["hotpotqa", "2wikimultihopqa"])
    parser.add_argument("--config", default="A_nopass")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--dtype", default="float32", choices=["bfloat16", "float32"])
    parser.add_argument("--max_new_tokens", type=int, default=None, help="Override every hop's budget (smoke tests).")
    parser.add_argument("--output_dir", default="logs")
    parser.add_argument("--noise_floor_dir", default=None,
                        help="Run directory of scripts/a1_noise_floor.py; its summary.json is reported next to the "
                             "answer agreement.")
    parser.add_argument("--dry_run", action="store_true", help="No weights: settings, rule, memory, prompts.")
    add_protocol_arguments(parser)
    # This variant is A1 on the D3 stream, so D3 alone is the default. Add --fix_d1_hop0 --fix_d1_receivers --fix_d4
    # (or --protocol v2) to run it under more of the protocol.
    parser.set_defaults(protocol="v1", fix_d3=True)
    return parser.parse_args(argv)


def penalty_scope_warning(repetition_penalty: float, switches: ProtocolSwitches) -> Optional[str]:
    """A warning when D1 is on with a real penalty: the free-running text chain below still penalises the whole text.

    The gated numbers (length, continuity, KL, decisive top-1) are teacher-forced on the cache arm's own tokens and do
    not depend on the penalty. Only the reported answer agreement does.
    """
    d1_on = switches.fix_d1_hop0 or switches.fix_d1_receivers
    if d1_on and repetition_penalty != 1.0:
        return ("D1 is on with repetition_penalty != 1.0: the cache arm's penalty covers generated tokens only, the "
                "text chain's (model.generate on the whole text) still covers the whole text, so the reported answer "
                "agreement mixes two penalty scopes. The gated numbers are unaffected.")
    return None


def check_noise_floor_summary(summary: dict, model_name: str, source: str) -> None:
    """Refuse a noise floor measured on another stream or for another model (SystemExit with the reason).

    scripts/a1_noise_floor.py writes "stream": "d3" only when run with --fix_d3; a summary without it was measured on
    the old stream, where Mistral prompts carry a BOS in every turn and relayed turns have no stop token."""
    if summary.get("stream") != "d3":
        raise SystemExit(f"{source} was made on the old stream (no stream d3 in its summary); this script gates the "
                         f"D3 stream. Rerun scripts/a1_noise_floor.py with --fix_d3.")
    measured_for = (summary.get("meta") or {}).get("args", {}).get("model")
    if measured_for is not None and measured_for != model_name:
        raise SystemExit(f"{source} was measured for {measured_for}, this run is {model_name}.")


def read_noise_floor(noise_floor_dir: Optional[str], model_name: str) -> Optional[dict]:
    if noise_floor_dir is None:
        return None
    summary_path = Path(noise_floor_dir) / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    check_noise_floor_summary(summary, model_name, str(summary_path))
    return summary


def main():
    args = parse_args()
    switches = switches_from_args(args)
    if not switches.fix_d3:
        raise SystemExit("this variant tests the D3 stream: leave --fix_d3 on (the default)")
    print(describe_switches(switches))
    noise_floor = read_noise_floor(args.noise_floor_dir, args.model)
    warning = penalty_scope_warning(args.repetition_penalty, switches)
    if warning is not None:
        print(f"WARNING: {warning}")
    if args.dry_run:
        dry_run_v2(args, switches)
        return
    torch.manual_seed(args.seed)

    from run import load_dataset_samples
    model, tok = a1.load_model_with_dtype(args.model, args.device, args.dtype)
    samples = load_dataset_samples(args.dataset, "validation", n=args.start + args.n)[args.start:]

    pipe, kind = Evaluator(model, tok, device=args.device, switches=switches)._build_pipeline(
        args.config, None, dataset=args.dataset, greedy=True)
    if kind != "multi":
        raise SystemExit(f"{args.config} is not a KV-relay chain config (got {kind})")
    if pipe.config.causal_audit_mode != "none":
        raise SystemExit("A1 tests the plain real-cache relay; pass a config without an audit mode")
    pipe.config.generation_kwargs = dict(pipe.config.generation_kwargs, do_sample=False,
                                         repetition_penalty=args.repetition_penalty)
    if args.max_new_tokens is not None:
        pipe.config.intermediate_max_new_tokens = args.max_new_tokens
        pipe.config.final_max_new_tokens = args.max_new_tokens

    recorder = a1.HopRecorder(pipe)
    recorder.install()
    spy = a1.ForwardSpy(model)
    spy.install()

    meta = {
        "script": "scripts/a1_cache_equals_text_v2.py", "model": args.model, "dataset": args.dataset,
        "config": args.config, "seed": args.seed, "repetition_penalty": args.repetition_penalty,
        "protocol_switches": switches.as_dict(), "generation_kwargs": pipe.config.generation_kwargs,
        "intermediate_max_new_tokens": pipe.config.intermediate_max_new_tokens,
        "final_max_new_tokens": pipe.config.final_max_new_tokens,
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "dtype": str(next(model.parameters()).dtype), "versions": library_versions(), "git": git_info(),
    }
    out_dir = Path(args.output_dir) / f"a1v2_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    rows: List[dict] = []
    with open(out_dir / "rows.jsonl", "w", encoding="utf-8") as rows_file, \
         open(out_dir / "contexts.txt", "w", encoding="utf-8") as ctx_file:
        for offset, sample in enumerate(samples):
            idx = args.start + offset
            row = run_one_question_v2(pipe, recorder, spy, sample, args.dataset, args.max_new_tokens, args.device)
            cache_hops = row.pop("_cache_hops")
            if offset < N_CONTEXT_EXAMPLES:
                ctx_file.write(decoded_context_block_v2(pipe, cache_hops, idx))
                ctx_file.flush()
            row = {"idx": idx, **row, "meta": meta}
            rows_file.write(json.dumps(row, default=str) + "\n")
            rows_file.flush()
            rows.append(row)
            print(f"[a1v2] idx {idx}: same_parsed={row['same_parsed_answer']} top1_min={row['top1_agree_min']:.4f} "
                  f"continuity_problems={row['n_continuity_problems']} capped={row['n_capped_hops']} "
                  f"cache={row['cache_arm']['correct']} text={row['text_arm']['correct']}")
            del cache_hops
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    spy.uninstall()
    model_is_fp32 = next(model.parameters()).dtype == torch.float32
    summary = summarize_v2(rows, model_is_fp32, noise_floor)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"[a1v2] GATE {'PASSED' if summary['verdict']['passed'] else 'FAILED'} -> {out_dir}")


if __name__ == "__main__":
    main()
