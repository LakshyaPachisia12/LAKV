"""A1 follow-up rules 7 and 8 (docs/A1_FOLLOWUP_RULES.md, declared in commit d828350): same-prefix logits.

For each question in --indices this script
  1. runs the cache arm (the old pipeline's relay) and the free-running text arm, recording at every
     decoding step the argmax token and the top-5 logits (harness.same_prefix.ArgmaxStepSpy: argmax is
     what greedy decoding picks, not torch.topk's order, so exact ties are visible);
  2. finds the first divergence: the first (hop, generated index) where the two arms' argmax ids differ;
  3. at that step, computes next-token logits on the identical prefix three ways (rule 8) and prints the
     top-5 tokens with logits and the top-1 minus top-2 gap for each:
       (a) text arm, incremental decode as generated;
       (b) text arm, one full forward pass over the prefix (stream + receiver prompt + generated tokens);
       (c) cache arm, one full forward pass from the relayed cache;
     and, as extra context, (d) cache arm, incremental decode as generated;
  4. prints whether the token ids of the two arms' inputs are identical (rule 7): the stream the relayed
     cache stands for vs the text arm's stream, for every receiver hop, and the generated prefix at the
     divergence step;
  5. self-checks the instrument: recorded argmax ids must equal the ids actually generated.

Rule 8's operationalization is fixed in harness/same_prefix.py (module docstring): two reports differ if
their argmax tokens differ or their gaps differ by more than 2 logits; (a) vs (b) -> decode_vs_prefill;
else (c) vs (b) -> relay_changes_distribution; else neither_clause_met. Nothing in the existing rules or
thresholds is changed. These follow-ups were added after the first gate result.

GPU (run by the user):
  python scripts/a1_same_prefix_logits.py --indices 13 19 22 23 30 44
Add 43 to also check the Finalizer divergence. No model (prints the plan and an approximate prefix):
  python scripts/a1_same_prefix_logits.py --dry_run
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from harness.a1_checks import cache_token_stream  # noqa: E402
from harness.a1_divergence import first_divergent_hop  # noqa: E402
from harness.relay_scripts import stub_model  # noqa: E402
from harness.same_prefix import (  # noqa: E402
    GAP_THRESHOLD_LOGITS,
    TOP_K,
    ArgmaxStepSpy,
    argmax_ids,
    expected_divergence,
    format_report,
    last_row_full_forward,
    prefix_parts,
    receiver_stream_checks,
    report_from_logits,
    report_from_step,
    rule8_verdict,
    run_text_arm,
)

RULE8_INDICES = [13, 19, 22, 23, 30, 44]
GATE_RUN_DEFAULT = "logs/a1_20261126_103113"
DRY_RUN_TAIL_TOKENS = 10


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--indices", type=int, nargs="+", default=RULE8_INDICES)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--dataset", default="hotpotqa", choices=["hotpotqa", "2wikimultihopqa"])
    parser.add_argument("--config", default="A_nopass")
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=TOP_K)
    parser.add_argument("--gate_run_dir", default=GATE_RUN_DEFAULT,
                        help="Read-only; used by --dry_run to show the expected divergence step.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", default="logs")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args(argv)


# ── instruments ─────────────────────────────────────────────────────────────


def install_instruments(pipe, model, a1_module, margins_module, top_k: int):
    """Hop recorder (true generated ids, injected caches), argmax step spy, and the hop labeler.

    Install order matters and matches scripts/a1_divergence_margins.py: recorder first, then spy, then labeler.
    """
    recorder = a1_module.HopRecorder(pipe)
    recorder.install()
    spy = ArgmaxStepSpy(model, top_k=top_k)
    spy.install()
    labeler = margins_module.HopLabeler(pipe, spy, "cache")
    labeler.install()
    return recorder, spy, labeler


def instrument_self_check(pipe, recorder, spy, text_hops: List[dict], result, stop_ids) -> Dict[str, object]:
    """Recorded argmax ids must equal the ids actually generated (the margin run's recorder did not)."""
    n_hops = pipe.config.n_agents
    cache_hops_ok = True
    for hop in range(n_hops - 1):
        if argmax_ids(spy.steps[f"cache_hop{hop}"]) != list(recorder.hops[hop]["gen_ids"]):
            cache_hops_ok = False
    text_hops_ok = True
    for hop in range(n_hops):
        if argmax_ids(spy.steps[f"text_hop{hop}"]) != list(text_hops[hop]["gen_ids"]):
            text_hops_ok = False
    final_ids = [i for i in argmax_ids(spy.steps[f"cache_hop{n_hops - 1}"]) if i not in set(stop_ids)]
    final_text_ok = pipe.tokenizer.decode(final_ids, skip_special_tokens=True) == result.answer
    return {"cache_hops_before_last_match_generated": cache_hops_ok,
            "text_hops_match_generated": text_hops_ok,
            "cache_final_hop_decodes_to_returned_answer": final_text_ok,
            "ok": bool(cache_hops_ok and text_hops_ok and final_text_ok)}


def step_or_none(steps: List[dict], index: int) -> Optional[dict]:
    if 0 <= index < len(steps):
        return steps[index]
    return None


# ── one question ────────────────────────────────────────────────────────────


def analyse_question(a1_module, pipe, recorder, labeler, spy, idx: int, sample: dict, top_k: int, device) -> dict:
    question = sample["question"]
    model = pipe.model
    decode = pipe.tokenizer.decode
    n_hops = pipe.config.n_agents

    recorder.reset()
    labeler.reset()
    result = pipe.run(question)
    text_hops = run_text_arm(pipe, spy, question)

    cache_ids = [argmax_ids(spy.steps[f"cache_hop{h}"]) for h in range(n_hops)]
    text_ids = [argmax_ids(spy.steps[f"text_hop{h}"]) for h in range(n_hops)]
    self_check = instrument_self_check(pipe, recorder, spy, text_hops, result, sorted(pipe._eos_ids))
    stream_checks = receiver_stream_checks(recorder.hops, text_hops, cache_ids, text_ids)
    hop, index = first_divergent_hop(cache_ids, text_ids)

    row = {"idx": idx, "hop": hop, "index": index, "instrument_self_check": self_check,
           "stream_checks": stream_checks, "gold": sample["answer"], "cache_answer": result.answer,
           "text_answer": text_hops[-1]["gen_ids"] and decode(text_hops[-1]["gen_ids"], skip_special_tokens=True)}
    if hop is None:
        row["note"] = "no divergence between the arms' argmax ids in this run"
        return row

    parts = prefix_parts(text_hops, hop, index)
    cache_generated_prefix = cache_ids[hop][:index]
    row["inputs_identical"] = {
        "stream": cache_token_stream(recorder.hops, hop) == parts["stream"],
        "receiver_prompt": list(recorder.hops[hop]["prompt_ids"]) == parts["prompt"],
        "generated_prefix": cache_generated_prefix == parts["generated"],
    }
    row["prefix_lengths"] = {"stream": len(parts["stream"]), "prompt": len(parts["prompt"]),
                             "generated": len(parts["generated"])}

    text_step = step_or_none(spy.steps[f"text_hop{hop}"], index)
    cache_step = step_or_none(spy.steps[f"cache_hop{hop}"], index)
    report_a = report_from_step(text_step, decode)
    report_d = report_from_step(cache_step, decode)

    full_ids = parts["stream"] + parts["prompt"] + parts["generated"]
    report_b = report_from_logits(last_row_full_forward(model, full_ids, device), decode, top_k)

    report_c = None
    if hop >= 1:
        injected_kv = recorder.hops[hop]["injected_kv"]
        own_ids = parts["prompt"] + parts["generated"]
        logits = a1_module.logits_on_top_of_cache(model, injected_kv, own_ids, device)
        report_c = report_from_logits(logits[-1], decode, top_k)

    row["reports"] = {"a_text_incremental": report_a, "b_text_full_forward": report_b,
                      "c_cache_full_forward": report_c, "d_cache_incremental": report_d}
    row["rule8"] = rule8_verdict(report_a, report_b, report_c)
    return row


def print_question(row: dict) -> None:
    print(f"===== idx {row['idx']} =====")
    check = row["instrument_self_check"]
    print(f"instrument self-check: {'OK' if check['ok'] else 'FAILED'} {check}")
    for entry in row["stream_checks"]:
        print(f"token ids, receiver hop {entry['hop']}: streams identical {entry['identical']} "
              f"(cache {entry['len_cache_stream']}, text {entry['len_text_stream']}), relayed-cache length matches "
              f"stream {entry['cache_len_matches_stream']}, upstream outputs identical {entry['upstream_identical']}")
    if row["hop"] is None:
        print(f"first divergence: none. {row['note']}")
        print()
        return
    print(f"first divergence (argmax ids): hop {row['hop']}, generated index {row['index']}")
    print(f"inputs at that step identical: {row['inputs_identical']}; prefix lengths {row['prefix_lengths']}")
    reports = row["reports"]
    print(format_report("(a) text arm, incremental decode as generated ", reports["a_text_incremental"]))
    print(format_report("(b) text arm, one full forward over the prefix ", reports["b_text_full_forward"]))
    print(format_report("(c) cache arm, one full forward from the cache  ", reports["c_cache_full_forward"]))
    print(format_report("(d) cache arm, incremental decode (extra)       ", reports["d_cache_incremental"]))
    verdict = row["rule8"]
    print(f"rule 8 verdict: {verdict['verdict']} | a vs b: {verdict['a_vs_b']} | c vs b: {verdict['c_vs_b']} "
          f"| c vs a: {verdict['c_vs_a']}")
    print()


def summarize(rows: List[dict]) -> Dict[str, object]:
    verdicts: Dict[str, int] = {}
    n_no_divergence = 0
    n_instrument_failed = 0
    n_stream_mismatch = 0
    for row in rows:
        if not row["instrument_self_check"]["ok"]:
            n_instrument_failed += 1
        for entry in row["stream_checks"]:
            if entry["upstream_identical"] and not entry["identical"]:
                n_stream_mismatch += 1
        if row["hop"] is None:
            n_no_divergence += 1
            continue
        name = row["rule8"]["verdict"]
        verdicts[name] = verdicts.get(name, 0) + 1
    return {"n_questions": len(rows), "n_no_divergence": n_no_divergence, "rule8_verdicts": verdicts,
            "n_instrument_self_check_failed": n_instrument_failed,
            "n_rule7_violations": n_stream_mismatch,
            "rule7_note": "a violation is a receiver hop whose upstream outputs are identical but whose "
                          "relayed-cache token stream differs from the text arm's",
            "gap_threshold_logits": GAP_THRESHOLD_LOGITS}


# ── dry run ─────────────────────────────────────────────────────────────────


def read_gate_rows(gate_dir: Path) -> Dict[int, dict]:
    path = gate_dir / "rows.jsonl"
    rows: Dict[int, dict] = {}
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[row["idx"]] = row
    return rows


def approximate_prefix(tokenizer, pipe, question: str, saved: dict, hop: int, index: int) -> Dict[str, object]:
    """Prefix at (hop, index) rebuilt from the gate run's SAVED texts re-tokenized (approximate)."""
    def ids_of(text: str) -> List[int]:
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    stream: List[int] = []
    for earlier in range(hop):
        stream += pipe._agent_input_ids(question, earlier)[0].tolist()
        stream += ids_of(saved["text_arm"]["hop_outputs"][earlier])
    prompt = pipe._agent_input_ids(question, hop)[0].tolist()
    generated = ids_of(saved["text_arm"]["hop_outputs"][hop])[:index]
    full = stream + prompt + generated
    return {"stream": len(stream), "prompt": len(prompt), "generated": len(generated), "total": len(full),
            "tail": tokenizer.decode(full[-DRY_RUN_TAIL_TOKENS:])}


def dry_run(args) -> None:
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from lakv.evaluator import Evaluator
    from run import load_dataset_samples

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    layers = AutoConfig.from_pretrained(args.model).num_hidden_layers
    eos = GenerationConfig.from_pretrained(args.model).eos_token_id
    pipe, _kind = Evaluator(stub_model(layers, eos), tokenizer, device="cpu")._build_pipeline(
        args.config, None, dataset=args.dataset, greedy=True)
    samples = load_dataset_samples(args.dataset, "validation", n=max(args.indices) + 1)
    gate_rows = read_gate_rows(REPO / args.gate_run_dir)

    print(f"model {args.model} ({args.dtype}); config {args.config}; repetition_penalty {args.repetition_penalty}; "
          f"indices {args.indices}; top_k {args.top_k}")
    print(f"rule 8 threshold: {GAP_THRESHOLD_LOGITS} logits in the top-1 minus top-2 gap, or a different argmax token")
    print("per question this will compute: (a) text incremental, (b) text full forward, (c) cache full forward, "
          "(d) cache incremental (extra); and the token-id identity of both arms' streams (rule 7)")
    print(f"expected divergence below comes from the saved texts of {args.gate_run_dir} (read-only), re-tokenized, "
          "so it is approximate; the real run finds it from the argmax ids")
    for idx in args.indices:
        question = samples[idx]["question"]
        lengths = [len(tokenizer(text, add_special_tokens=False)["input_ids"])
                   for text in [tokenizer.decode(pipe._agent_input_ids(question, k)[0].tolist())
                                for k in range(pipe.config.n_agents)]]
        print(f"--- idx {idx}: prompt tokens per agent {lengths}")
        saved = gate_rows.get(idx)
        if saved is None:
            print("    no saved gate row; expected divergence unknown")
            continue
        hop, index = expected_divergence(
            saved, lambda text: tokenizer(text, add_special_tokens=False)["input_ids"])
        if hop is None:
            print("    saved texts of the two arms are identical: no divergence expected")
            continue
        prefix = approximate_prefix(tokenizer, pipe, question, saved, hop, index)
        print(f"    expected first divergence: hop {hop}, generated index {index}")
        print(f"    approximate prefix at that step: stream {prefix['stream']} + receiver prompt {prefix['prompt']} "
              f"+ generated {prefix['generated']} = {prefix['total']} tokens")
        print(f"    prefix ends with: {prefix['tail']!r}")


# ── main ────────────────────────────────────────────────────────────────────


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        dry_run(args)
        return

    import a1_cache_equals_text as a1
    import a1_divergence_margins as margins
    from lakv.evaluator import Evaluator
    from lakv.run_metadata import git_info, library_versions
    from run import load_dataset_samples

    model, tokenizer = a1.load_model_with_dtype(args.model, args.device, args.dtype)
    samples = load_dataset_samples(args.dataset, "validation", n=max(args.indices) + 1)
    pipe, _kind = Evaluator(model, tokenizer, device=args.device)._build_pipeline(
        args.config, None, dataset=args.dataset, greedy=True)
    pipe.config.generation_kwargs = dict(pipe.config.generation_kwargs, do_sample=False,
                                         repetition_penalty=args.repetition_penalty)
    recorder, spy, labeler = install_instruments(pipe, model, a1, margins, args.top_k)

    meta = {"script": "scripts/a1_same_prefix_logits.py", "args": vars(args), "versions": library_versions(),
            "git": git_info(), "gap_threshold_logits": GAP_THRESHOLD_LOGITS,
            "note": "follow-up added after the first gate result; rules 7-9 declared in docs/A1_FOLLOWUP_RULES.md"}
    out_dir = Path(args.output_dir) / f"a1_same_prefix_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(out_dir / "rows.jsonl", "w", encoding="utf-8") as rows_file:
        for idx in args.indices:
            row = analyse_question(a1, pipe, recorder, labeler, spy, idx, samples[idx], args.top_k, args.device)
            print_question(row)
            rows_file.write(json.dumps({**row, "meta": meta}, default=str) + "\n")
            rows_file.flush()
            rows.append(row)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary = summarize(rows)
    (out_dir / "summary.json").write_text(json.dumps({"summary": summary, "meta": meta}, indent=2, default=str))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
