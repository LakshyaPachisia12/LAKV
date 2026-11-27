"""A1 follow-up (rule 3 of docs/A1_FOLLOWUP_RULES.md): text-vs-text noise floor.

Runs the A1 text arm (scripts/a1_cache_equals_text.py::run_text_chain) twice on the same
questions, once with attn_implementation=sdpa and once with eager, on one loaded model
(switched with model.set_attn_implementation). Reports raw and parsed answer agreement
between the two, and teacher-forced top-1 agreement (all positions and decisive
positions, same margin as the frozen A1 rule) on the sdpa run's tokens.

Rule 3: if the gate's relay-vs-text parsed-answer agreement is within 2 questions of this
text-vs-text agreement, the 7B gap is at the noise floor. The gate numbers are read
(read-only) from --gate_run_dir/summary.json; both runs must use the same questions.

Rule 3 is only evaluated against a gate of the SAME model (the gate's meta.json names it) and, with --fix_d3, never
against the old-stream gate: otherwise it is skipped and the output says so.

--fix_d3: measure on the D3 stream (the one scripts/a1_cache_equals_text_v2.py gates): every relayed turn ends with its
stop token and a prompt that follows earlier text carries no second BOS. Without it the old stream is measured, as before.
scripts/a1_cache_equals_text_v2.py refuses a noise-floor directory made without --fix_d3.

These follow-ups were added after the first gate result.

GPU (run by the user):
  python scripts/a1_noise_floor.py --n 50
No model:
  python scripts/a1_noise_floor.py --dry_run
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from harness.a1_checks import cache_token_stream, logit_agreement, pooled_top1  # noqa: E402
from harness.a1_divergence import agreement_counts  # noqa: E402
from harness.relay_scripts import abbreviate_passages, agent_prompt_texts, stub_model  # noqa: E402

# Rule 3 of docs/A1_FOLLOWUP_RULES.md (pre-declared in commit 56ff989).
NOISE_FLOOR_TOLERANCE_QUESTIONS = 2
IMPLEMENTATIONS = ("sdpa", "eager")
N_DRY_RUN = 3


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--dataset", default="hotpotqa", choices=["hotpotqa", "2wikimultihopqa"])
    parser.add_argument("--config", default="A_nopass")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--gate_run_dir", default="logs/a1_20261126_103113")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", default="logs")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--fix_d3", action="store_true",
                        help="measure on the D3 stream (stop token after every relayed turn, no second BOS), the "
                             "stream of scripts/a1_cache_equals_text_v2.py")
    return parser.parse_args(argv)


def set_attention(model, implementation: str) -> None:
    model.set_attn_implementation(implementation)
    actual = model.config._attn_implementation
    if actual != implementation:
        raise RuntimeError(f"asked for {implementation} attention, model reports {actual}")


def noise_floor_verdict(gate_same: int, gate_n: int, text_same: int, text_n: int) -> Dict[str, object]:
    """Rule 3: relay-vs-text agreement within 2 questions of text-vs-text agreement."""
    if gate_n != text_n:
        return {"comparable": False, "reason": f"gate n={gate_n}, noise-floor n={text_n}"}
    gap = abs(text_same - gate_same)
    return {"comparable": True, "relay_vs_text_same": gate_same, "text_vs_text_same": text_same,
            "n": text_n, "gap_questions": gap, "tolerance": NOISE_FLOOR_TOLERANCE_QUESTIONS,
            "at_noise_floor": gap <= NOISE_FLOOR_TOLERANCE_QUESTIONS}


def read_gate(gate_dir: Path) -> Dict[str, int]:
    summary = json.loads((gate_dir / "summary.json").read_text(encoding="utf-8"))
    verdict = summary["verdict"]
    return {"same": verdict["n_same_parsed_answer"], "n": verdict["n_questions"]}


def gate_model(gate_dir: Path) -> Optional[str]:
    """The model the gate run used (its meta.json), or None if the gate does not say."""
    meta_path = gate_dir / "meta.json"
    if not meta_path.exists():
        return None
    return json.loads(meta_path.read_text(encoding="utf-8")).get("model")


def rule3_result(model_name: str, fix_d3: bool, gate_dir: Path, text_same: int, text_n: int) -> Dict[str, object]:
    """Rule 3 against the gate in `gate_dir`, or a skip with the reason.

    Skipped when the gate is another model's (or does not say which), and with --fix_d3 (the gate in the default
    directory was measured on the old stream, so it is not comparable with a D3-stream noise floor)."""
    gate_for = gate_model(gate_dir)
    if gate_for != model_name:
        return {"comparable": False, "skipped": True,
                "reason": f"rule 3 skipped: the gate in {gate_dir.name} is for {gate_for or 'an unknown model'}, "
                          f"this run is {model_name}"}
    if fix_d3:
        return {"comparable": False, "skipped": True,
                "reason": f"rule 3 skipped: the gate in {gate_dir.name} was measured on the old stream, this run is "
                          f"on the D3 stream"}
    gate = read_gate(gate_dir)
    return noise_floor_verdict(gate["same"], gate["n"], text_same, text_n)


def old_stream(hops: List[dict], hop_idx: int) -> List[int]:
    """The relayed tokens on the old stream (the default): the sender's last sampled token is not in the cache."""
    return cache_token_stream(hops, hop_idx)


def compare_hops(a1, model, hops_ref: List[dict], device, relayed_stream: Callable = old_stream) -> List[dict]:
    """Teacher-forced sdpa-vs-eager logits on the sdpa run's own tokens, per receiver hop.

    relayed_stream(hops, hop_idx) gives the text the receiver is given first: the old stream by default, the D3
    stream with --fix_d3."""
    comparisons = []
    for hop_idx in range(1, len(hops_ref)):
        stream = relayed_stream(hops_ref, hop_idx)
        token_ids = hops_ref[hop_idx]["prompt_ids"] + hops_ref[hop_idx]["gen_ids"]
        set_attention(model, "sdpa")
        sdpa_logits, _ = a1.logits_and_cache_from_text(model, stream, token_ids, device)
        set_attention(model, "eager")
        eager_logits, _ = a1.logits_and_cache_from_text(model, stream, token_ids, device)
        comparisons.append({"hop": hop_idx,
                            "logits": logit_agreement(eager_logits, sdpa_logits,
                                                      decisive_margin=a1.DECISIVE_MARGIN_LOGITS)})
    set_attention(model, "sdpa")
    return comparisons


def d3_stream_functions(pipe):
    """(text chain, relayed stream) of the D3 stream, taken from the A1 v2 script so both measure the same thing."""
    import a1_cache_equals_text_v2 as v2

    def text_chain(pipe_, question, max_new_tokens):
        return v2.run_text_chain_v2(pipe_, question, max_new_tokens)

    def relayed_stream(hops, hop_idx):
        return v2.relayed_stream(hops, hop_idx, pipe._eos_ids, v2.stop_id_of(pipe))

    return text_chain, relayed_stream


def meta_args(args) -> dict:
    """The arguments saved in the metadata. --fix_d3 is left out when off, so a default run's files do not change."""
    return {key: value for key, value in vars(args).items() if not (key == "fix_d3" and not value)}


def dry_run(args) -> None:
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig, PreTrainedModel
    from lakv.evaluator import Evaluator
    from lakv.protocol import ProtocolSwitches
    from run import load_dataset_samples

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    layers = AutoConfig.from_pretrained(args.model).num_hidden_layers
    eos = GenerationConfig.from_pretrained(args.model).eos_token_id
    switches = ProtocolSwitches(fix_d3=True) if args.fix_d3 else ProtocolSwitches()
    pipe, _ = Evaluator(stub_model(layers, eos), tokenizer, device="cpu", switches=switches)._build_pipeline(
        args.config, None, dataset=args.dataset, greedy=True)
    samples = load_dataset_samples(args.dataset, "validation", n=N_DRY_RUN)
    print(f"model {args.model} ({args.dtype}); questions {args.start}..{args.start + args.n - 1}; "
          f"repetition_penalty {args.repetition_penalty}")
    print(f"attention implementations: {IMPLEMENTATIONS}; runtime switch available: "
          f"{hasattr(PreTrainedModel, 'set_attn_implementation')}")
    print(f"rule 3: at noise floor if |gate same - text-vs-text same| <= {NOISE_FLOOR_TOLERANCE_QUESTIONS}; "
          f"gate read from {args.gate_run_dir}/summary.json")
    skipped = rule3_result(args.model, args.fix_d3, REPO / args.gate_run_dir, 0, args.n)
    if skipped.get("skipped"):
        print(f"WARNING: {skipped['reason']}")
    if args.fix_d3:
        import a1_cache_equals_text_v2 as v2

        print(f"stream: D3 (--fix_d3); tokenizer bos_token_id={tokenizer.bos_token_id}, "
              f"eos_token_id={tokenizer.eos_token_id} (the stop token appended to every relayed turn); "
              f"model stop ids {pipe._eos_ids}")
    else:
        print("stream: old (no --fix_d3)")
    for idx, sample in enumerate(samples):
        print(f"===== question {idx} | gold: {sample['answer']!r} =====")
        if args.fix_d3:
            print(f"receiver prompts before/after the D3 BOS rule: "
                  f"{v2.describe_receiver_prompts(pipe, sample['question'])}")
        for agent_idx, text in enumerate(agent_prompt_texts(pipe, sample["question"])):
            print(f"--- agent {agent_idx} prompt (text arm; receivers also get earlier turns as tokens) ---")
            print(abbreviate_passages(text))


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        dry_run(args)
        return

    import a1_cache_equals_text as a1
    import torch
    from lakv.evaluator import Evaluator, score_sample
    from lakv.protocol import ProtocolSwitches
    from lakv.run_metadata import git_info, library_versions
    from run import load_dataset_samples

    model, tok = a1.load_model_with_dtype(args.model, args.device, args.dtype)
    samples = load_dataset_samples(args.dataset, "validation", n=args.start + args.n)[args.start:]
    switches = ProtocolSwitches(fix_d3=True) if args.fix_d3 else ProtocolSwitches()
    pipe, _ = Evaluator(model, tok, device=args.device, switches=switches)._build_pipeline(
        args.config, None, dataset=args.dataset, greedy=True)
    if args.fix_d3:
        text_chain, relayed_stream = d3_stream_functions(pipe)
    else:
        text_chain, relayed_stream = a1.run_text_chain, old_stream
    pipe.config.generation_kwargs = dict(pipe.config.generation_kwargs, do_sample=False,
                                         repetition_penalty=args.repetition_penalty)

    out_dir = Path(args.output_dir) / f"a1_noise_floor_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"script": "scripts/a1_noise_floor.py", "args": meta_args(args), "versions": library_versions(),
            "git": git_info(), "note": "follow-up added after the first gate result"}

    rows = []
    raw = {name: {} for name in IMPLEMENTATIONS}
    parsed = {name: {} for name in IMPLEMENTATIONS}
    with open(out_dir / "rows.jsonl", "w", encoding="utf-8") as f:
        for offset, sample in enumerate(samples):
            idx = args.start + offset
            hops_by_impl = {}
            for name in IMPLEMENTATIONS:
                set_attention(model, name)
                hops_by_impl[name] = text_chain(pipe, sample["question"], None)
                answer = hops_by_impl[name][-1]["text"]
                pred, _ok, _f1 = score_sample(args.dataset, answer, sample["answer"])
                raw[name][idx] = answer
                parsed[name][idx] = pred
            set_attention(model, "sdpa")
            row = {"idx": idx,
                   "answers": {name: raw[name][idx] for name in IMPLEMENTATIONS},
                   "parsed": {name: parsed[name][idx] for name in IMPLEMENTATIONS},
                   "hop_comparisons": compare_hops(a1, model, hops_by_impl["sdpa"], args.device, relayed_stream),
                   "meta": meta}
            f.write(json.dumps(row, default=str) + "\n")
            f.flush()
            rows.append(row)
            print(f"[noise] idx {idx}: same raw {raw['sdpa'][idx] == raw['eager'][idx]} "
                  f"same parsed {parsed['sdpa'][idx] == parsed['eager'][idx]}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    raw_counts = agreement_counts(raw["sdpa"], raw["eager"])
    parsed_counts = agreement_counts(parsed["sdpa"], parsed["eager"])
    rule3 = rule3_result(args.model, args.fix_d3, REPO / args.gate_run_dir, parsed_counts["same"], parsed_counts["n"])
    if rule3.get("skipped"):
        print(f"[noise] {rule3['reason']}")
    summary = {"raw_answer_agreement": raw_counts, "parsed_answer_agreement": parsed_counts,
               "top1_agreement": pooled_top1(rows), "rule3": rule3, "meta": meta}
    if args.fix_d3:
        summary["stream"] = "d3"
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "meta"}, indent=2))


if __name__ == "__main__":
    main()
