"""Gate A1 (PLAN.md): does a relayed KV cache equal the same tokens given as text?

For each question this script:
  1. runs the OLD pipeline's chain (default config A_nopass, the hidden-passage
     chain behind the headline numbers) with greedy decoding, and records every
     hop: prompt ids, generated ids, the cache each receiver was handed, and every
     model forward call's positions and attention mask;
  2. checks position-id and mask continuity on every forward call, and that each
     injected cache is exactly as long as the tokens it stands for;
  3. recomputes, from scratch, the cache those tokens would produce as text and
     compares it with the relayed cache (K/V difference);
  4. teacher-forces each receiver's own prompt + output through the model twice,
     once on top of the relayed cache and once on top of the same tokens as text,
     and compares the logits position by position;
  5. runs a free-running TEXT chain (each receiver gets the earlier turns as
     token ids, same prompts, same greedy settings) and compares the final answer.

Pass rule: see the FROZEN PASS RULE block below (applied by
harness/a1_checks.py::gate_verdict). Frozen in the commit "freeze A1 pass rule,
report filtered and unfiltered", before any 7B GPU result was seen. Do not change it.

Writes, under --output_dir/a1_<timestamp>/:
  rows.jsonl      one line per question (prompts, outputs, scores, metrics, meta)
  contexts.txt    the decoded full receiver context for the first 3 questions
  summary.json    the gate verdict plus aggregate metrics (made from rows.jsonl)

Repetition penalty: the old pipeline uses 1.05, applied differently on its cache
path (penalty over generated tokens only) and on plain generate() (penalty over
the prompt too). A1 tests the relay mechanics, so the default here is 1.0 on
both arms. Pass --repetition_penalty 1.05 to see the pipeline's real setting.

Example (GPU, run by the user):
  python scripts/a1_cache_equals_text.py --n 50
CPU smoke test of the script itself (tiny model, a few tokens):
  python scripts/a1_cache_equals_text.py --model Qwen/Qwen2.5-0.5B-Instruct \
      --device cpu --n 2 --max_new_tokens 16 --output_dir scratch_a1
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.a1_checks import (  # noqa: E402
    cache_token_stream,
    check_forward_call,
    first_divergence,
    gate_verdict,
    generated_tokens_in_cache,
    kv_difference,
    logit_agreement,
    pooled_top1,
)
from lakv.evaluator import Evaluator, score_sample  # noqa: E402
from lakv.pipeline import LAKVPipeline  # noqa: E402
from lakv.run_metadata import git_info, library_versions  # noqa: E402

N_CONTEXT_EXAMPLES = 3

# ── FROZEN PASS RULE (gate A1). Do not change these after the freeze commit. ──
# A position is "decisive" when the text arm's top-1 logit beats its runner-up by
# at least this many logits; bf16 rounding can flip near-ties but not these.
DECISIVE_MARGIN_LOGITS = 1.0
# Every question: top-1 agreement on decisive positions, in every receiver hop.
MIN_TOP1_AGREEMENT_DECISIVE = 0.99
# Every question: mean KL(cache || text) over positions, in every receiver hop, in nats.
# Chosen as about 7x the largest bf16 rounding value seen in the 1.5B smoke run (0.007).
MAX_MEAN_KL_NATS = 0.05
# Fraction of questions whose parsed final answer is the same in both arms.
MIN_ANSWER_AGREEMENT = 0.95
# Plus, always: zero position/mask continuity problems and zero cache-length mismatches.
PASS_RULE = {
    "decisive_margin_logits": DECISIVE_MARGIN_LOGITS,
    "min_top1_agreement_decisive": MIN_TOP1_AGREEMENT_DECISIVE,
    "max_mean_kl_nats": MAX_MEAN_KL_NATS,
    "min_answer_agreement": MIN_ANSWER_AGREEMENT,
    "max_continuity_problems": 0,
    "max_length_problems": 0,
}


# ── recording the cache arm ─────────────────────────────────────────────────


class ForwardSpy:
    """Wraps model.forward and records positions and mask of every call."""

    def __init__(self, model):
        self.model = model
        self.original_forward = model.forward
        self.calls: List[dict] = []
        self.active = False

    def install(self):
        self.model.forward = self._spy

    def uninstall(self):
        self.model.forward = self.original_forward

    def _spy(self, *args, **kwargs):
        if self.active:
            self.calls.append(self._describe_call(args, kwargs))
        return self.original_forward(*args, **kwargs)

    @staticmethod
    def _describe_call(args, kwargs) -> dict:
        input_ids = kwargs.get("input_ids")
        if input_ids is None and len(args) > 0:
            input_ids = args[0]
        past = kwargs.get("past_key_values")
        past_len = 0
        if past is not None:
            past_len = int(past.get_seq_length())

        positions = kwargs.get("position_ids")
        if positions is None:
            cache_position = kwargs.get("cache_position")
            if cache_position is not None:
                positions = cache_position.unsqueeze(0)
        pos_start = None
        pos_end = None
        if positions is not None:
            pos_start = int(positions[0, 0].item())
            pos_end = int(positions[0, -1].item())

        mask = kwargs.get("attention_mask")
        mask_len = None
        mask_zeros = None
        if mask is not None and mask.dim() == 2:
            mask_len = int(mask.shape[1])
            mask_zeros = int((mask == 0).sum().item())

        return {
            "past_len": past_len,
            "input_len": int(input_ids.shape[1]),
            "pos_start": pos_start,
            "pos_end": pos_end,
            "mask_len": mask_len,
            "mask_zeros": mask_zeros,
        }


class HopRecorder:
    """Wraps the pipeline's two generation methods and records every hop."""

    def __init__(self, pipe: LAKVPipeline):
        self.pipe = pipe
        self.original_intermediate = pipe._generate_intermediate_with_hidden
        self.original_final = pipe._generate
        self.hops: List[dict] = []

    def install(self):
        self.pipe._generate_intermediate_with_hidden = self._intermediate
        self.pipe._generate = self._final

    def reset(self):
        self.hops = []

    def _intermediate(self, input_ids, injected_kv_tuple=None, max_new=None, position_offset=0,
                      receiver_prompt_len=None, hidden_positions=None):
        out_kv, last_hidden, text = self.original_intermediate(
            input_ids, injected_kv_tuple, max_new=max_new, position_offset=position_offset,
            receiver_prompt_len=receiver_prompt_len, hidden_positions=hidden_positions)
        injected_len = cache_length(injected_kv_tuple)
        prompt_len = int(input_ids.shape[1])
        out_len = cache_length(out_kv)
        self.hops.append({
            "prompt_ids": input_ids[0].tolist(),
            "gen_ids": list(self.pipe._last_generated_ids),
            "n_gen_in_cache": out_len - injected_len - prompt_len,
            "injected_kv": injected_kv_tuple,
            "injected_len": injected_len,
            "position_offset": position_offset,
            "hidden_positions_used": hidden_positions is not None,
            "text": text,
        })
        return out_kv, last_hidden, text

    def _final(self, input_ids, injected_kv_tuple=None, max_new_tokens=None, position_offset=0,
               receiver_prompt_len=None, capture_confidence=False, hidden_positions=None):
        text, confidence = self.original_final(
            input_ids, injected_kv_tuple, max_new_tokens=max_new_tokens,
            position_offset=position_offset, receiver_prompt_len=receiver_prompt_len,
            capture_confidence=capture_confidence, hidden_positions=hidden_positions)
        self.hops.append({
            "prompt_ids": input_ids[0].tolist(),
            # The final hop's generated ids are not kept by the pipeline. For
            # teacher forcing we re-tokenize its text; both arms get the same ids.
            "gen_ids": self.pipe.tokenizer(text, add_special_tokens=False)["input_ids"],
            "n_gen_in_cache": 0,
            "injected_kv": injected_kv_tuple,
            "injected_len": cache_length(injected_kv_tuple),
            "position_offset": position_offset,
            "hidden_positions_used": hidden_positions is not None,
            "text": text,
        })
        return text, confidence


def cache_length(kv_tuple) -> int:
    if kv_tuple is None:
        return 0
    return int(kv_tuple[0][0].shape[2])


# ── the two teacher-forced computations ─────────────────────────────────────


def logits_on_top_of_cache(model, injected_kv, token_ids: List[int], device) -> torch.Tensor:
    """Logits for token_ids when the prefix is the relayed cache (pipeline convention)."""
    cache = LAKVPipeline._to_dynamic_cache(injected_kv)
    prefix_len = cache_length(injected_kv)
    ids = torch.tensor([token_ids], device=device)
    positions = torch.arange(prefix_len, prefix_len + len(token_ids), device=device).unsqueeze(0)
    mask = torch.ones((1, prefix_len + len(token_ids)), dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids=ids, past_key_values=cache, position_ids=positions,
                    attention_mask=mask, use_cache=True)
    return out.logits[0]


def logits_and_cache_from_text(model, stream: List[int], token_ids: List[int], device):
    """Logits for token_ids when the prefix is given as text, plus the prefix's own cache."""
    ids = torch.tensor([stream + token_ids], device=device)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True, logits_to_keep=len(token_ids))
    prefix_kv = []
    for k, v in LAKVPipeline._to_tuple(out.past_key_values):
        prefix_kv.append((k[:, :, :len(stream)], v[:, :, :len(stream)]))
    return out.logits[0], prefix_kv


def compare_receiver_hop(model, hops: List[dict], hop_idx: int, device) -> dict:
    """Cache vs text for one receiver hop: lengths, K/V, teacher-forced logits."""
    hop = hops[hop_idx]
    stream = cache_token_stream(hops, hop_idx)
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

    cache_logits = logits_on_top_of_cache(model, hop["injected_kv"], token_ids, device)
    text_logits, text_prefix_kv = logits_and_cache_from_text(model, stream, token_ids, device)
    result["logits"] = logit_agreement(cache_logits, text_logits,
                                       decisive_margin=DECISIVE_MARGIN_LOGITS)
    result["kv"] = kv_difference(hop["injected_kv"], text_prefix_kv)
    return result


# ── the free-running text chain ─────────────────────────────────────────────


def run_text_chain(pipe: LAKVPipeline, question: str, max_new_tokens: Optional[int]) -> List[dict]:
    """Same prompts and settings, but each receiver gets earlier turns as token ids."""
    model = pipe.model
    device = pipe.device
    hops: List[dict] = []
    for agent_idx in range(pipe.config.n_agents):
        prompt_ids = pipe._agent_input_ids(question, agent_idx)[0].tolist()
        stream = cache_token_stream(hops, agent_idx)
        is_last = agent_idx == pipe.config.n_agents - 1
        if max_new_tokens is not None:
            budget = max_new_tokens
        elif is_last:
            budget = pipe.config.final_max_new_tokens
        else:
            budget = pipe.config.intermediate_max_new_tokens

        ids = torch.tensor([stream + prompt_ids], device=device)
        with torch.no_grad():
            out = model.generate(input_ids=ids, max_new_tokens=budget,
                                 **pipe.config.generation_kwargs)
        gen_ids = out[0, ids.shape[1]:].tolist()
        text = pipe.tokenizer.decode(gen_ids, skip_special_tokens=True)
        hops.append({
            "prompt_ids": prompt_ids,
            "gen_ids": gen_ids,
            "n_gen_in_cache": generated_tokens_in_cache(gen_ids),
            "text": text,
        })
    return hops


# ── one question ────────────────────────────────────────────────────────────


def run_one_question(pipe, recorder, spy, sample, dataset, max_new_tokens, device) -> dict:
    question = sample["question"]
    gold = sample["answer"]

    recorder.reset()
    spy.calls = []
    spy.active = True
    t0 = time.perf_counter()
    cache_result = pipe.run(question)
    cache_seconds = time.perf_counter() - t0
    spy.active = False
    cache_hops = recorder.hops

    continuity_problems = []
    for call_idx, call in enumerate(spy.calls):
        for problem in check_forward_call(call):
            continuity_problems.append(f"call {call_idx}: {problem}")

    hop_comparisons = []
    for hop_idx in range(1, len(cache_hops)):
        hop_comparisons.append(compare_receiver_hop(pipe.model, cache_hops, hop_idx, device))

    t0 = time.perf_counter()
    text_hops = run_text_chain(pipe, question, max_new_tokens)
    text_seconds = time.perf_counter() - t0

    cache_answer = cache_result.answer
    text_answer = text_hops[-1]["text"]
    cache_pred, cache_ok, cache_f1 = score_sample(dataset, cache_answer, gold)
    text_pred, text_ok, text_f1 = score_sample(dataset, text_answer, gold)

    intermediate_divergence = []
    for hop_idx in range(len(cache_hops) - 1):
        intermediate_divergence.append(
            first_divergence(cache_hops[hop_idx]["gen_ids"], text_hops[hop_idx]["gen_ids"]))

    top1_values = [c["logits"]["top1_agree_decisive"] for c in hop_comparisons if "logits" in c]
    n_length_problems = sum(1 for c in hop_comparisons if not c["length_ok"])
    n_offset_or_mask = sum(1 for c in hop_comparisons
                           if c["position_offset"] != 0 or c["hidden_positions_used"])

    tok = pipe.tokenizer
    return {
        "gold": gold,
        "agent_prompts": [tok.decode(h["prompt_ids"]) for h in cache_hops],
        "cache_arm": {
            "hop_outputs": [h["text"] for h in cache_hops],
            "answer": cache_answer, "pred": cache_pred, "correct": int(bool(cache_ok)),
            "f1": cache_f1, "seconds": cache_seconds,
        },
        "text_arm": {
            "hop_outputs": [h["text"] for h in text_hops],
            "answer": text_answer, "pred": text_pred, "correct": int(bool(text_ok)),
            "f1": text_f1, "seconds": text_seconds,
        },
        "same_raw_answer": cache_answer == text_answer,
        "same_parsed_answer": cache_pred == text_pred,
        "intermediate_first_divergence": intermediate_divergence,
        "hop_comparisons": hop_comparisons,
        "top1_agree_min": min(top1_values) if top1_values else 0.0,
        "n_forward_calls": len(spy.calls),
        "continuity_problems": continuity_problems[:20],
        "n_continuity_problems": len(continuity_problems) + n_offset_or_mask,
        "n_length_problems": n_length_problems,
        "_cache_hops": cache_hops,
    }


def decoded_context_block(tok, hops: List[dict], idx: int) -> str:
    """Full decoded context each receiver saw, special tokens kept."""
    lines = [f"===== question idx {idx} ====="]
    for hop_idx in range(1, len(hops)):
        stream = cache_token_stream(hops, hop_idx)
        lines.append(f"----- receiver hop {hop_idx}: relayed cache ({len(stream)} tokens) -----")
        lines.append(tok.decode(stream))
        lines.append(f"----- receiver hop {hop_idx}: own prompt ({len(hops[hop_idx]['prompt_ids'])} tokens) -----")
        lines.append(tok.decode(hops[hop_idx]["prompt_ids"]))
    lines.append("")
    return "\n".join(lines)


# ── summary (computed from the rows only) ───────────────────────────────────


def summarize(rows: List[dict]) -> Dict[str, object]:
    verdict = gate_verdict(rows,
                           min_answer_agreement=MIN_ANSWER_AGREEMENT,
                           min_top1_agreement=MIN_TOP1_AGREEMENT_DECISIVE,
                           max_mean_kl=MAX_MEAN_KL_NATS)
    per_hop: Dict[int, Dict[str, List[float]]] = {}
    for row in rows:
        for comp in row["hop_comparisons"]:
            if "logits" not in comp:
                continue
            bucket = per_hop.setdefault(comp["hop"], {"top1_agree": [], "top1_agree_decisive": [],
                                                      "mean_kl": [], "max_abs_diff": [],
                                                      "kv_relative_error": []})
            bucket["top1_agree"].append(comp["logits"]["top1_agree"])
            bucket["top1_agree_decisive"].append(comp["logits"]["top1_agree_decisive"])
            bucket["mean_kl"].append(comp["logits"]["mean_kl"])
            bucket["max_abs_diff"].append(comp["logits"]["max_abs_diff"])
            bucket["kv_relative_error"].append(comp["kv"]["relative_error"])

    hop_summary = {}
    for hop_idx, bucket in sorted(per_hop.items()):
        hop_summary[str(hop_idx)] = {
            "n": len(bucket["top1_agree"]),
            "top1_agree_min": min(bucket["top1_agree"]),
            "top1_agree_mean": sum(bucket["top1_agree"]) / len(bucket["top1_agree"]),
            "top1_agree_decisive_min": min(bucket["top1_agree_decisive"]),
            "mean_kl_max": max(bucket["mean_kl"]),
            "max_abs_logit_diff_max": max(bucket["max_abs_diff"]),
            "kv_relative_error_max": max(bucket["kv_relative_error"]),
        }

    n = len(rows)
    penalties = set()
    for row in rows:
        penalties.add(row["meta"]["repetition_penalty"])
    if len(penalties) == 1:
        repetition_penalty = penalties.pop()
    else:
        repetition_penalty = sorted(penalties)

    return {
        "verdict": verdict,
        "pass_rule": PASS_RULE,
        "repetition_penalty": repetition_penalty,
        "top1_agreement": pooled_top1(rows),
        "per_receiver_hop": hop_summary,
        "n_same_raw_answer": sum(1 for r in rows if r["same_raw_answer"]),
        "cache_arm_accuracy": sum(r["cache_arm"]["correct"] for r in rows) / max(n, 1),
        "text_arm_accuracy": sum(r["text_arm"]["correct"] for r in rows) / max(n, 1),
        "n_score_disagreements": sum(1 for r in rows
                                     if r["cache_arm"]["correct"] != r["text_arm"]["correct"]),
    }


# ── main ────────────────────────────────────────────────────────────────────


def load_model_with_dtype(model_name: str, device: str, dtype: str):
    """bfloat16: the old pipeline's own loader (run.load_model). float32: same settings, fp32."""
    if dtype == "bfloat16":
        from run import load_model
        return load_model(model_name, device)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32, device_map=device,
                                                 attn_implementation="sdpa")
    model.eval()
    return model, tok


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dataset", default="hotpotqa", choices=["hotpotqa", "2wikimultihopqa"])
    parser.add_argument("--config", default="A_nopass",
                        help="Old-pipeline config to test (A_nopass = hidden-passage chain; A = visible).")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--start", type=int, default=0, help="First question index.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"],
                        help="float32 removes most rounding noise (strict mechanics check; "
                             "a 7B model in fp32 does not fit on a 24 GB GPU).")
    parser.add_argument("--max_new_tokens", type=int, default=None,
                        help="Override every hop's budget (for smoke tests only).")
    parser.add_argument("--output_dir", default="logs")
    parser.add_argument("--dry_run", action="store_true",
                        help="No weights: print settings, the frozen rule, a memory estimate and the "
                             "first 3 questions' prompts.")
    parser.add_argument("--summarize_only", default=None, metavar="RUN_DIR",
                        help="Do not run anything: re-score RUN_DIR/rows.jsonl with the frozen rule "
                             "and write RUN_DIR/summary_frozen_rule.json (existing files untouched).")
    return parser.parse_args()


def read_rows(rows_path: Path) -> List[dict]:
    rows = []
    with open(rows_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def rows_have_decisive_fields(rows: List[dict]) -> bool:
    for row in rows:
        for comp in row["hop_comparisons"]:
            if "logits" in comp and "top1_agree_decisive" not in comp["logits"]:
                return False
    return True


def summarize_existing_run(run_dir: Path) -> None:
    rows = read_rows(run_dir / "rows.jsonl")
    if not rows_have_decisive_fields(rows):
        raise SystemExit(f"{run_dir}: rows lack decisive-position fields (made by a version "
                         f"older than commit 95ef196); cannot apply the frozen rule")
    summary = summarize(rows)
    out_path = run_dir / "summary_frozen_rule.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; not overwriting")
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"[a1] GATE {'PASSED' if summary['verdict']['passed'] else 'FAILED'} -> {out_path}")


def dry_run(args) -> None:
    """Settings, frozen rule, memory estimate and prompts, without loading weights."""
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from harness.memory import a1_peak_estimate, a1_worst_case_lengths, qwen2_param_count
    from harness.relay_scripts import abbreviate_passages, agent_prompt_texts, stub_model
    from run import load_dataset_samples

    tok = AutoTokenizer.from_pretrained(args.model)
    cfg = AutoConfig.from_pretrained(args.model)
    eos = GenerationConfig.from_pretrained(args.model).eos_token_id
    pipe, _kind = Evaluator(stub_model(cfg.num_hidden_layers, eos), tok, device="cpu")._build_pipeline(
        args.config, None, dataset=args.dataset, greedy=True)
    budget = args.max_new_tokens or pipe.config.intermediate_max_new_tokens

    samples = load_dataset_samples(args.dataset, "validation", n=args.start + args.n)[args.start:]
    hop0_max = 0
    receiver_max = 0
    for sample in samples:
        prompts = agent_prompt_texts(pipe, sample["question"])
        hop0_max = max(hop0_max, len(tok(prompts[0], add_special_tokens=False)["input_ids"]))
        for text in prompts[1:]:
            receiver_max = max(receiver_max, len(tok(text, add_special_tokens=False)["input_ids"]))
    lengths = a1_worst_case_lengths(hop0_max, receiver_max, budget, pipe.config.n_agents)

    head_dim = cfg.hidden_size // cfg.num_attention_heads
    n_params = qwen2_param_count(cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads,
                                 cfg.num_key_value_heads, cfg.intermediate_size, cfg.vocab_size,
                                 bool(getattr(cfg, "tie_word_embeddings", False)))
    bytes_per_value = 4 if args.dtype == "float32" else 2
    estimate = a1_peak_estimate(n_params, cfg.num_hidden_layers, cfg.num_attention_heads,
                                cfg.num_key_value_heads, head_dim, cfg.intermediate_size, cfg.vocab_size,
                                bytes_per_value, lengths["max_seq"], lengths["max_receiver_tokens"])

    print(f"model {args.model}; dtype {args.dtype}; config {args.config}; questions "
          f"{args.start}..{args.start + args.n - 1}; repetition_penalty {args.repetition_penalty}; "
          f"token budget per hop {budget}")
    print(f"frozen pass rule: {PASS_RULE}")
    print(f"longest hop-0 prompt {hop0_max} tokens, longest receiver prompt {receiver_max}; worst case "
          f"(every hop uses its full budget): sequence {lengths['max_seq']}, receiver tokens "
          f"{lengths['max_receiver_tokens']}")
    print("peak memory estimate (GB, arithmetic): " +
          ", ".join(f"{name} {value:.2f}" for name, value in estimate.items()))
    for idx, sample in enumerate(samples[:N_CONTEXT_EXAMPLES]):
        print(f"===== question {args.start + idx} | gold: {sample['answer']!r} =====")
        for agent_idx, text in enumerate(agent_prompt_texts(pipe, sample["question"])):
            print(f"--- agent {agent_idx} prompt ---")
            print(abbreviate_passages(text))


def main():
    args = parse_args()
    if args.dry_run:
        dry_run(args)
        return
    if args.summarize_only is not None:
        summarize_existing_run(Path(args.summarize_only))
        return
    torch.manual_seed(args.seed)

    from run import load_dataset_samples
    model, tok = load_model_with_dtype(args.model, args.device, args.dtype)
    samples = load_dataset_samples(args.dataset, "validation", n=args.start + args.n)
    samples = samples[args.start:]

    pipe, kind = Evaluator(model, tok, device=args.device)._build_pipeline(
        args.config, None, dataset=args.dataset, greedy=True)
    if kind != "multi":
        raise SystemExit(f"{args.config} is not a KV-relay chain config (got {kind})")
    if pipe.config.causal_audit_mode != "none":
        raise SystemExit("A1 tests the plain real-cache relay; pass a config without an audit mode")
    pipe.config.generation_kwargs = dict(pipe.config.generation_kwargs,
                                         do_sample=False,
                                         repetition_penalty=args.repetition_penalty)
    if args.max_new_tokens is not None:
        pipe.config.intermediate_max_new_tokens = args.max_new_tokens
        pipe.config.final_max_new_tokens = args.max_new_tokens

    recorder = HopRecorder(pipe)
    recorder.install()
    spy = ForwardSpy(model)
    spy.install()

    meta = {
        "script": "scripts/a1_cache_equals_text.py",
        "model": args.model, "dataset": args.dataset, "config": args.config,
        "seed": args.seed, "repetition_penalty": args.repetition_penalty,
        "generation_kwargs": pipe.config.generation_kwargs,
        "intermediate_max_new_tokens": pipe.config.intermediate_max_new_tokens,
        "final_max_new_tokens": pipe.config.final_max_new_tokens,
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "dtype": str(next(model.parameters()).dtype),
        "versions": library_versions(), "git": git_info(),
    }

    out_dir = Path(args.output_dir) / f"a1_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    rows: List[dict] = []
    with open(out_dir / "rows.jsonl", "w", encoding="utf-8") as rows_file, \
         open(out_dir / "contexts.txt", "w", encoding="utf-8") as ctx_file:
        for offset, sample in enumerate(samples):
            idx = args.start + offset
            row = run_one_question(pipe, recorder, spy, sample, args.dataset,
                                   args.max_new_tokens, args.device)
            cache_hops = row.pop("_cache_hops")
            if offset < N_CONTEXT_EXAMPLES:
                ctx_file.write(decoded_context_block(tok, cache_hops, idx))
                ctx_file.flush()
            row = {"idx": idx, **row, "meta": meta}
            rows_file.write(json.dumps(row, default=str) + "\n")
            rows_file.flush()
            rows.append(row)
            print(f"[a1] idx {idx}: same_parsed={row['same_parsed_answer']} "
                  f"top1_min={row['top1_agree_min']:.4f} "
                  f"continuity_problems={row['n_continuity_problems']} "
                  f"cache={row['cache_arm']['correct']} text={row['text_arm']['correct']}")
            del cache_hops
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    spy.uninstall()
    summary = summarize(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"[a1] GATE {'PASSED' if summary['verdict']['passed'] else 'FAILED'} -> {out_dir}")


if __name__ == "__main__":
    main()
