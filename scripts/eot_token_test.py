"""Does keeping the sender's end-of-turn token in the relayed cache change the receiver?

The old pipeline never feeds a turn's last sampled token back through the model, so
when a sender stops on its end-of-turn token (Qwen: <|im_end|>), that token is not
in the cache it passes on. The receiver then reads "...answer<|im_start|>system..."
with no turn end in between (logs/AUDIT.md). This script runs the same questions
two ways on the hidden-passage chain (A_nopass, real cache):

  as_is     the relayed cache exactly as the old pipeline builds it;
  eot_kept  after each sender turn that ended on an end-of-turn token, that token
            is run through the model once, so it is in the cache handed on.

Only the end-of-turn token is added, not the template's trailing newline.

Writes, under --output_dir/eot_<timestamp>/:
  rows.jsonl    one line per question per arm: every agent's prompt, every hop's output,
                answer, 0/1 score, per-hop cache length and whether the token was added, meta
  summary.json  accuracy per arm; exact McNemar (b, c) and paired bootstrap CI, as_is vs eot_kept

GPU (run by the user):
  python scripts/eot_token_test.py              # Qwen2.5-7B, HotpotQA, n=100
No model, prints the first 3 questions' prompts and the turn boundary:
  python scripts/eot_token_test.py --dry_run
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from harness.relay_scripts import (  # noqa: E402
    abbreviate_passages,
    agent_prompt_texts,
    append_token_to_cache,
    eot_to_append,
    needs_eot_append,
    stub_model,
)

CONFIG = "A_nopass"
ARMS = ("as_is", "eot_kept")
N_DRY_RUN = 3


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dataset", default="hotpotqa", choices=["hotpotqa", "2wikimultihopqa"])
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--output_dir", default="results/eot_token")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry_run", action="store_true",
                        help="Build and print the first 3 questions' prompts; no model is loaded.")
    return parser.parse_args(argv)


# ── the eot_kept arm ────────────────────────────────────────────────────────


class EotKeeper:
    """Wraps one pipeline's intermediate-hop generation to keep the end-of-turn token."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.original = pipe._generate_intermediate_with_hidden
        self.hop_log: List[dict] = []

    def install(self):
        self.pipe._generate_intermediate_with_hidden = self._generate

    def reset(self):
        self.hop_log = []

    def _generate(self, input_ids, injected_kv_tuple=None, max_new=None, position_offset=0,
                  receiver_prompt_len=None, hidden_positions=None):
        kv, last_hidden, text = self.original(
            input_ids, injected_kv_tuple, max_new=max_new, position_offset=position_offset,
            receiver_prompt_len=receiver_prompt_len, hidden_positions=hidden_positions)
        kv, entry = self.maybe_append(kv, input_ids, injected_kv_tuple)
        self.hop_log.append(entry)
        return kv, last_hidden, text

    def maybe_append(self, kv, input_ids, injected_kv_tuple):
        pipe = self.pipe
        gen_ids = list(pipe._last_generated_ids)
        cache_len = int(kv[0][0].shape[2])
        injected_len = 0
        if injected_kv_tuple is not None:
            injected_len = int(injected_kv_tuple[0][0].shape[2])
        entry = {"cache_len_before": cache_len, "n_gen": len(gen_ids), "eot_appended": False}
        token = eot_to_append(gen_ids, pipe._eos_ids)
        if token is None:
            return kv, entry
        if not needs_eot_append(cache_len, injected_len, int(input_ids.shape[1]), len(gen_ids)):
            return kv, entry
        kv = append_token_to_cache(pipe.model, kv, token, pipe.device,
                                   to_tuple=pipe._to_tuple, to_dynamic_cache=pipe._to_dynamic_cache)
        entry["eot_appended"] = True
        entry["cache_len_after"] = int(kv[0][0].shape[2])
        return kv, entry


# ── one question ────────────────────────────────────────────────────────────


def score_row(arm, idx, sample, prompts, result, hop_log, dataset, meta) -> dict:
    from lakv.evaluator import score_sample
    pred, ok, f1 = score_sample(dataset, result.answer, sample["answer"])
    return {"arm": arm, "idx": idx, "gold": sample["answer"], "agent_prompts": prompts,
            "hop_outputs": list(result.hop_texts) + [result.answer], "answer": result.answer,
            "pred": pred, "correct": int(bool(ok)), "f1": f1,
            "hop_cache": hop_log, "meta": meta}


def summarize(rows: List[dict]) -> Dict[str, object]:
    from harness.stats import bootstrap_diff_ci, exact_mcnemar_p, paired_counts
    outcomes = {arm: {} for arm in ARMS}
    n_appended = 0
    for row in rows:
        outcomes[row["arm"]][row["idx"]] = row["correct"]
        if row["arm"] == "eot_kept":
            n_appended += sum(1 for hop in row["hop_cache"] if hop["eot_appended"])
    counts = paired_counts(outcomes["as_is"], outcomes["eot_kept"])
    summary = {
        "n": counts["n"],
        "accuracy": {arm: 100.0 * sum(o.values()) / max(len(o), 1) for arm, o in outcomes.items()},
        "b_as_is_only": counts["a_only"],
        "c_eot_kept_only": counts["b_only"],
        "p_exact_mcnemar": exact_mcnemar_p(counts["a_only"], counts["b_only"]),
        "eot_tokens_appended": n_appended,
    }
    if counts["n"] > 0:
        summary["ci_as_is_minus_eot_kept"] = bootstrap_diff_ci(outcomes["as_is"], outcomes["eot_kept"])
    return summary


# ── dry run ─────────────────────────────────────────────────────────────────


def dry_run(args) -> None:
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from lakv.evaluator import Evaluator
    from run import load_dataset_samples

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    num_layers = AutoConfig.from_pretrained(args.model).num_hidden_layers
    eos = GenerationConfig.from_pretrained(args.model).eos_token_id
    evaluator = Evaluator(stub_model(num_layers, eos), tokenizer, device="cpu")
    pipe, _kind = evaluator._build_pipeline(args.config, None, dataset=args.dataset, greedy=True)

    eos_ids = sorted(pipe._eos_ids)
    eos_text = [tokenizer.decode([i]) for i in eos_ids]
    samples = load_dataset_samples(args.dataset, "validation", n=N_DRY_RUN)
    for idx, sample in enumerate(samples):
        print(f"===== question {idx} | gold: {sample['answer']!r} =====")
        for agent_idx, text in enumerate(agent_prompt_texts(pipe, sample["question"])):
            print(f"--- agent {agent_idx} prompt (both arms) ---")
            print(abbreviate_passages(text))
        print()
    print(f"end-of-turn token ids: {eos_ids} = {eos_text}")
    print("turn boundary seen by a receiver:")
    print("  as_is:    ...<sender's last answer token><|im_start|>system...")
    print("  eot_kept: ...<sender's last answer token><|im_end|><|im_start|>system...")


# ── main ────────────────────────────────────────────────────────────────────


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        dry_run(args)
        return

    from lakv.evaluator import Evaluator
    from lakv.run_metadata import git_info, library_versions
    from run import load_dataset_samples, load_model

    model, tokenizer = load_model(args.model, args.device)
    samples = load_dataset_samples(args.dataset, "validation", n=args.n)
    evaluator = Evaluator(model, tokenizer, device=args.device)
    pipe_as_is, _ = evaluator._build_pipeline(args.config, None, dataset=args.dataset, greedy=True)
    pipe_eot, _ = evaluator._build_pipeline(args.config, None, dataset=args.dataset, greedy=True)
    keeper = EotKeeper(pipe_eot)
    keeper.install()

    meta = {"script": "scripts/eot_token_test.py", "model": args.model, "dataset": args.dataset,
            "config": args.config, "generation_kwargs": pipe_as_is.config.generation_kwargs,
            "versions": library_versions(), "git": git_info()}
    out_dir = Path(args.output_dir) / f"eot_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(out_dir / "rows.jsonl", "w", encoding="utf-8") as rows_file:
        for idx, sample in enumerate(samples):
            prompts = agent_prompt_texts(pipe_as_is, sample["question"])
            result = pipe_as_is.run(sample["question"])
            plain_log = [{"cache_len": None, "eot_appended": False}]
            rows.append(score_row("as_is", idx, sample, prompts, result, plain_log, args.dataset, meta))

            keeper.reset()
            result = pipe_eot.run(sample["question"])
            rows.append(score_row("eot_kept", idx, sample, prompts, result, keeper.hop_log,
                                  args.dataset, meta))
            for row in rows[-2:]:
                rows_file.write(json.dumps(row, default=str) + "\n")
            rows_file.flush()
            print(f"[eot] idx {idx}: as_is={rows[-2]['correct']} eot_kept={rows[-1]['correct']} "
                  f"appended={sum(h['eot_appended'] for h in keeper.hop_log)}")

    summary = summarize(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
