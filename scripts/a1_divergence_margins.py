"""A1 follow-up (rule 4 of docs/A1_FOLLOWUP_RULES.md): margins at the first divergence.

For each question in --indices, reruns the cache arm (the old pipeline's relay, as in
scripts/a1_cache_equals_text.py) and the text arm (same tokens as text), recording the
top-1 and top-2 logit of every decoding step in both arms. Prints the first generated
token (hop, index) where the two arms differ and the top-1 minus top-2 logit gap at that
step in both arms. Then applies rule 4: if >= 80% of the differing questions diverge
where the TEXT arm's gap is < 0.5, the divergence is a near-tie flip.

--top_positions K also recomputes, per receiver hop, the K positions with the largest
max |logit difference| under teacher forcing (position = distance from the splice
boundary), which rows.jsonl of the gate run does not store.

These follow-ups were added after the first gate result. Margins are of raw logits; at
--repetition_penalty 1.0 (default, same as the gate run) greedy picks exactly the raw top-1.

GPU (run by the user):
  python scripts/a1_divergence_margins.py --indices 13 19 22 23 30 43 44 --top_positions 10
No model:
  python scripts/a1_divergence_margins.py --dry_run
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from harness.a1_checks import cache_token_stream, generated_tokens_in_cache  # noqa: E402
from harness.a1_divergence import (  # noqa: E402
    StepLogitSpy,
    chosen_ids,
    divergence_report,
    first_divergent_hop,
    keep_largest,
    top_position_diffs,
)
from harness.relay_scripts import abbreviate_passages, agent_prompt_texts, stub_model  # noqa: E402

# Rule 4 of docs/A1_FOLLOWUP_RULES.md (pre-declared in commit 56ff989).
NEAR_TIE_MARGIN = 0.5
NEAR_TIE_FRACTION = 0.8
GATE_RAW_DIFFER = [13, 19, 22, 23, 30, 43, 44]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--indices", type=int, nargs="+", default=GATE_RAW_DIFFER)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--dataset", default="hotpotqa", choices=["hotpotqa", "2wikimultihopqa"])
    parser.add_argument("--config", default="A_nopass")
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--top_positions", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", default="logs")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args(argv)


def near_tie_verdict(reports: List[dict]) -> dict:
    """Rule 4: share of diverging questions whose text-arm gap at divergence is < 0.5."""
    diverging = [r for r in reports if r["hop"] is not None]
    n_near_tie = 0
    for r in diverging:
        margin = r.get("text_margin")
        if margin is not None and margin < NEAR_TIE_MARGIN:
            n_near_tie += 1
    fraction = n_near_tie / len(diverging) if diverging else None
    holds = fraction is not None and fraction >= NEAR_TIE_FRACTION
    return {"n_diverging": len(diverging), "n_near_tie": n_near_tie, "fraction": fraction,
            "rule": f">= {NEAR_TIE_FRACTION:.0%} with text-arm gap < {NEAR_TIE_MARGIN}",
            "near_tie_flip": holds}


class HopLabeler:
    """Labels the step spy with the current hop while the pipeline generates."""

    def __init__(self, pipe, spy: StepLogitSpy, arm: str):
        self.pipe = pipe
        self.spy = spy
        self.arm = arm
        self.hop = 0
        self.inner_intermediate = pipe._generate_intermediate_with_hidden
        self.inner_final = pipe._generate

    def install(self):
        self.pipe._generate_intermediate_with_hidden = self._intermediate
        self.pipe._generate = self._final

    def reset(self):
        self.hop = 0

    def _labelled(self, function, *args, **kwargs):
        self.spy.start(f"{self.arm}_hop{self.hop}")
        try:
            return function(*args, **kwargs)
        finally:
            self.spy.stop()
            self.hop += 1

    def _intermediate(self, *args, **kwargs):
        return self._labelled(self.inner_intermediate, *args, **kwargs)

    def _final(self, *args, **kwargs):
        return self._labelled(self.inner_final, *args, **kwargs)


def text_chain_steps(pipe, spy: StepLogitSpy, question: str) -> List[List[int]]:
    """The text arm (as in a1_cache_equals_text.run_text_chain), labelling each hop."""
    hops = []
    ids_by_hop = []
    for agent_idx in range(pipe.config.n_agents):
        prompt_ids = pipe._agent_input_ids(question, agent_idx)[0].tolist()
        stream = cache_token_stream(hops, agent_idx)
        is_last = agent_idx == pipe.config.n_agents - 1
        budget = pipe.config.final_max_new_tokens if is_last else pipe.config.intermediate_max_new_tokens
        ids = torch.tensor([stream + prompt_ids], device=pipe.device)
        spy.start(f"text_hop{agent_idx}")
        with torch.no_grad():
            out = pipe.model.generate(input_ids=ids, max_new_tokens=budget, **pipe.config.generation_kwargs)
        spy.stop()
        gen_ids = out[0, ids.shape[1]:].tolist()
        hops.append({"prompt_ids": prompt_ids, "gen_ids": gen_ids,
                     "n_gen_in_cache": generated_tokens_in_cache(gen_ids)})
        ids_by_hop.append(gen_ids)
    return ids_by_hop


def run_question(a1, pipe, recorder, labeler, spy, idx, sample, top_positions, device) -> dict:
    recorder.reset()
    labeler.reset()
    pipe.run(sample["question"])
    n_hops = pipe.config.n_agents
    cache_steps = [spy.steps[f"cache_hop{h}"] for h in range(n_hops)]
    cache_ids = [chosen_ids(s) for s in cache_steps]

    n_id_mismatch = 0
    for h in range(n_hops - 1):
        if cache_ids[h] != list(recorder.hops[h]["gen_ids"]):
            n_id_mismatch += 1

    text_generated = text_chain_steps(pipe, spy, sample["question"])
    text_steps = [spy.steps[f"text_hop{h}"] for h in range(n_hops)]
    text_ids = [chosen_ids(s) for s in text_steps]
    for h in range(n_hops):
        if text_ids[h] != text_generated[h]:
            n_id_mismatch += 1

    hop, index = first_divergent_hop(cache_ids, text_ids)
    report = divergence_report(hop, index, cache_steps, text_steps)
    tok = pipe.tokenizer
    for name in ("cache", "text"):
        for which in ("top1", "top2"):
            key = f"{name}_{which}_id"
            if key in report:
                report[f"{name}_{which}_token"] = tok.decode([report[key]])
    row = {"idx": idx, **report, "chosen_vs_generated_mismatches": n_id_mismatch}

    if top_positions > 0:
        positions = []
        for h in range(1, len(recorder.hops)):
            hop_rec = recorder.hops[h]
            stream = cache_token_stream(recorder.hops, h)
            token_ids = hop_rec["prompt_ids"] + hop_rec["gen_ids"]
            cache_logits = a1.logits_on_top_of_cache(pipe.model, hop_rec["injected_kv"], token_ids, device)
            text_logits, _kv = a1.logits_and_cache_from_text(pipe.model, stream, token_ids, device)
            positions.extend(top_position_diffs(cache_logits, text_logits, token_ids, idx, h, top_positions))
        for item in positions:
            item["input_token"] = tok.decode([item["input_token_id"]])
            if item["next_token_id"] is not None:
                item["next_token"] = tok.decode([item["next_token_id"]])
        row["top_positions"] = keep_largest(positions, top_positions)
    return row


def dry_run(args) -> None:
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from lakv.evaluator import Evaluator
    from run import load_dataset_samples

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    layers = AutoConfig.from_pretrained(args.model).num_hidden_layers
    eos = GenerationConfig.from_pretrained(args.model).eos_token_id
    pipe, _ = Evaluator(stub_model(layers, eos), tokenizer, device="cpu")._build_pipeline(
        args.config, None, dataset=args.dataset, greedy=True)
    samples = load_dataset_samples(args.dataset, "validation", n=max(args.indices) + 1)
    print(f"indices: {args.indices}; config {args.config}; repetition_penalty {args.repetition_penalty}; "
          f"top_positions {args.top_positions}")
    print(f"rule 4: near-tie flip if {NEAR_TIE_FRACTION:.0%} of diverging questions have text-arm gap "
          f"< {NEAR_TIE_MARGIN}")
    for position, idx in enumerate(args.indices):
        prompts = agent_prompt_texts(pipe, samples[idx]["question"])
        lengths = [len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts]
        question_line = samples[idx]["question"].rsplit("Question: ", 1)[-1]
        print(f"--- idx {idx}: prompt tokens per agent {lengths}; question: {question_line}")
        if position == 0:
            for agent_idx, text in enumerate(prompts):
                print(f"    agent {agent_idx} prompt:")
                print(abbreviate_passages(text))
    print("steps per question: cache arm via the pipeline (step spy on), text arm via generate "
          "(step spy on); compare greedy choices hop by hop; report the first difference and both gaps.")


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        dry_run(args)
        return

    import a1_cache_equals_text as a1
    from lakv.evaluator import Evaluator
    from lakv.run_metadata import git_info, library_versions
    from run import load_dataset_samples

    model, tok = a1.load_model_with_dtype(args.model, args.device, args.dtype)
    samples = load_dataset_samples(args.dataset, "validation", n=max(args.indices) + 1)
    pipe, _ = Evaluator(model, tok, device=args.device)._build_pipeline(
        args.config, None, dataset=args.dataset, greedy=True)
    pipe.config.generation_kwargs = dict(pipe.config.generation_kwargs, do_sample=False,
                                         repetition_penalty=args.repetition_penalty)
    recorder = a1.HopRecorder(pipe)
    recorder.install()
    spy = StepLogitSpy(model)
    spy.install()
    labeler = HopLabeler(pipe, spy, "cache")
    labeler.install()

    out_dir = Path(args.output_dir) / f"a1_divergence_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"script": "scripts/a1_divergence_margins.py", "args": vars(args),
            "versions": library_versions(), "git": git_info(),
            "note": "follow-up added after the first gate result (docs/A1_FOLLOWUP_RULES.md)"}
    rows = []
    with open(out_dir / "rows.jsonl", "w", encoding="utf-8") as f:
        for idx in args.indices:
            row = run_question(a1, pipe, recorder, labeler, spy, idx, samples[idx],
                               args.top_positions, args.device)
            row["meta"] = meta
            f.write(json.dumps(row, default=str) + "\n")
            f.flush()
            rows.append(row)
            print(f"[div] idx {idx}: hop {row['hop']} index {row['index']} "
                  f"cache gap {row.get('cache_margin')} text gap {row.get('text_margin')} "
                  f"({row.get('cache_top1_token')!r} vs {row.get('text_top1_token')!r})")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    verdict = near_tie_verdict(rows)
    (out_dir / "summary.json").write_text(json.dumps({"rule4": verdict, "meta": meta}, indent=2, default=str))
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
