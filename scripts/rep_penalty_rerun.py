"""Rerun one hidden-chain cell (real, none, wrong) at a chosen repetition penalty.

Why: with repetition_penalty 1.05, a receiver with no cache penalizes its own prompt
tokens (plain generate over the prompt), while a receiver with a cache does not
(generate is handed only the first answer token). See logs/AUDIT.md. This script
reruns the cell's three arms with the same penalty, default 1.0, so the real/none
comparison no longer differs in that way.

It goes through run.py's normal experiment path (same donor pre-pass, checkpoints,
run metadata, experiment_results.json). On top of that it:
  - sets repetition_penalty on the "A" preset, which every arm here is built from
    (including the donor pre-pass);
  - writes prompts.jsonl: one line per question per arm, with every agent's exact
    prompt, every hop's output, the answer, the 0/1 score, audit logs, and meta
    (model, dataset, penalty, donor seed, package versions, git commit).
Donor pre-pass questions are logged too, marked phase = "donor_prepass".

Arms: real = A_nopass, none = A_nopass_audit_dropped, wrong = A_nopass_audit_length_matched.

GPU (run by the user):
  python scripts/rep_penalty_rerun.py                         # Qwen2.5-7B, HotpotQA, n=300, penalty 1.0
  python scripts/rep_penalty_rerun.py --repetition_penalty 1.05 --n 100
No model, prints the first 3 questions' prompts:
  python scripts/rep_penalty_rerun.py --dry_run
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from harness.relay_scripts import (  # noqa: E402
    CELL_ARMS,
    abbreviate_passages,
    agent_prompt_texts,
    question_index_map,
    set_repetition_penalty,
    stub_model,
)

N_DRY_RUN = 3
PRESET_BASE = "A"
DEFAULT_PROFILE = "profiles/qwen_gsm8k.json"  # required by run.py; unused by the A arms


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dataset", default="hotpotqa", choices=["hotpotqa", "2wikimultihopqa"])
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--arms", nargs="+", default=list(CELL_ARMS), choices=list(CELL_ARMS))
    parser.add_argument("--output_dir", default="results/rep_penalty")
    parser.add_argument("--resume_dir", default=None)
    parser.add_argument("--length_matched_pool_size", type=int, default=100)
    parser.add_argument("--donor_pool_dir", default=None)
    parser.add_argument("--pool_hop2_only", action="store_true",
                        help="Store only the hop-2 cache of each donor chain; hop 1 is sliced from it (about 48%% less "
                             "pool disk, same donors). Passed through to run.py. Default off.")
    parser.add_argument("--delete_pool_after_cell", action="store_true",
                        help="Delete the donor pool this run built once the wrong arm is saved as completed. A pool "
                             "reused from an earlier run is never deleted. Passed through to run.py. Default off.")
    parser.add_argument("--audit_donor_seed", type=int, default=0)
    parser.add_argument("--profile_path", default=DEFAULT_PROFILE)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry_run", action="store_true",
                        help="Build and print the first 3 questions' prompts; no model is loaded.")
    return parser.parse_args(argv)


def config_names(arms: List[str]) -> List[str]:
    return [CELL_ARMS[arm] for arm in arms]


def make_run_args(args) -> argparse.Namespace:
    """The argument namespace run.mode_experiment expects, for this cell."""
    return argparse.Namespace(
        model=args.model, dataset=args.dataset, task=args.dataset, mode="experiment",
        n_samples=args.n, configs=config_names(args.arms), profile_dir="profiles",
        profile_path=args.profile_path, output_dir=args.output_dir, resume_dir=args.resume_dir,
        device=args.device, arch="legacy", print_raw_outputs=False, greedy=False,
        length_matched_pool_size=args.length_matched_pool_size, donor_pool_dir=args.donor_pool_dir,
        hide_seed=0, audit_donor_seed=args.audit_donor_seed, n_calibration=50,
        pool_hop2_only=args.pool_hop2_only, delete_pool_after_cell=args.delete_pool_after_cell,
    )


# ── per-question prompt log ─────────────────────────────────────────────────


def build_row(cfg_name, idx, phase, prompts, result, gold, dataset, audit_logs, meta, skipped=None):
    """One JSONL line: everything one agent chain saw and produced for one question."""
    from lakv.evaluator import score_sample
    row = {"config": cfg_name, "idx": idx, "phase": phase, "agent_prompts": prompts,
           "audit_logs": audit_logs, "meta": meta}
    if skipped is not None:
        row["skipped"] = True
        row["skip_reason"] = skipped
        return row
    row["hop_outputs"] = list(result.hop_texts) + [result.answer]
    row["answer"] = result.answer
    if gold is not None:
        pred, ok, f1 = score_sample(dataset, result.answer, gold)
        row["pred"] = pred
        row["correct"] = int(bool(ok))
        row["f1"] = f1
    return row


class PromptLogger:
    """Wraps LAKVPipeline.run (class level) and writes one JSONL row per call."""

    def __init__(self, jsonl_path: Path, samples, n_scored: int, dataset: str, meta: dict):
        self.jsonl_path = jsonl_path
        self.index = question_index_map(samples, n_scored)
        self.gold = {s["question"]: s["answer"] for s in samples[:n_scored]}
        self.dataset = dataset
        self.meta = meta

    def install(self):
        from lakv.causal_audit import DonorUnavailable
        from lakv.evaluator import Evaluator
        from lakv.pipeline import LAKVPipeline

        logger = self
        original_run = LAKVPipeline.run
        original_build = Evaluator._build_pipeline

        def build_and_tag(evaluator, cfg_name, *args, **kwargs):
            pipe, kind = original_build(evaluator, cfg_name, *args, **kwargs)
            pipe._log_cfg_name = cfg_name
            return pipe, kind

        def run_and_log(pipe, question, receiver_question=None):
            prompts = agent_prompt_texts(pipe, question)
            try:
                result = original_run(pipe, question, receiver_question=receiver_question)
            except DonorUnavailable as error:
                logger.write(pipe, question, prompts, None, skipped=str(error))
                raise
            logger.write(pipe, question, prompts, result)
            return result

        Evaluator._build_pipeline = build_and_tag
        LAKVPipeline.run = run_and_log

    def write(self, pipe, question, prompts, result, skipped=None):
        idx = self.index.get(question)
        phase = "scored" if idx is not None else "donor_prepass"
        row = build_row(getattr(pipe, "_log_cfg_name", None), idx, phase, prompts, result,
                        self.gold.get(question), self.dataset,
                        list(getattr(pipe, "last_run_audit_logs", []) or []), self.meta, skipped=skipped)
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")


def run_meta(args) -> dict:
    from lakv.run_metadata import git_info, library_versions
    return {"script": "scripts/rep_penalty_rerun.py", "model": args.model, "dataset": args.dataset,
            "n": args.n, "repetition_penalty": args.repetition_penalty,
            "audit_donor_seed": args.audit_donor_seed, "versions": library_versions(), "git": git_info()}


# ── dry run ─────────────────────────────────────────────────────────────────


def dry_run_pipelines(model_name: str, dataset: str, arms: List[str]):
    """Real-preset pipelines on a stub model: the exact prompts, no weights."""
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from lakv.evaluator import Evaluator

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    num_layers = AutoConfig.from_pretrained(model_name).num_hidden_layers
    eos = GenerationConfig.from_pretrained(model_name).eos_token_id
    evaluator = Evaluator(stub_model(num_layers, eos), tokenizer, device="cpu")
    pipes = {}
    for arm in arms:
        cfg = CELL_ARMS[arm]
        if cfg.endswith("_audit_length_matched"):
            # Building it needs a donor pool. Its receivers use the base config's prompts;
            # only the relayed cache differs.
            cfg = CELL_ARMS["real"]
        pipe, _kind = evaluator._build_pipeline(cfg, None, dataset=dataset, greedy=False)
        pipes[arm] = pipe
    return pipes


def print_dry_run(samples, pipes, penalty: float) -> None:
    for pipe in pipes.values():
        set_kwargs = dict(pipe.config.generation_kwargs, repetition_penalty=penalty)
        pipe.config.generation_kwargs = set_kwargs
    reference_arm = list(pipes)[0]
    for idx, sample in enumerate(samples):
        print(f"===== question {idx} | gold: {sample['answer']!r} =====")
        reference = agent_prompt_texts(pipes[reference_arm], sample["question"])
        for agent_idx, text in enumerate(reference):
            print(f"--- agent {agent_idx} prompt (arm {reference_arm}) ---")
            print(abbreviate_passages(text))
        for arm, pipe in pipes.items():
            if arm == reference_arm:
                continue
            same = agent_prompt_texts(pipe, sample["question"]) == reference
            print(f"--- arm {arm} ({CELL_ARMS[arm]}): prompts identical to arm {reference_arm}: {same}")
        print()
    first = pipes[reference_arm]
    print(f"generation_kwargs (every arm): {first.config.generation_kwargs}")
    print(f"token budgets: intermediate {first.config.intermediate_max_new_tokens}, "
          f"final {first.config.final_max_new_tokens}")


def main(argv=None):
    args = parse_args(argv)
    from run import load_dataset_samples

    if args.dry_run:
        samples = load_dataset_samples(args.dataset, "validation", n=N_DRY_RUN)
        pipes = dry_run_pipelines(args.model, args.dataset, args.arms)
        print_dry_run(samples, pipes, args.repetition_penalty)
        return

    import run as run_module
    from lakv.evaluator import PRESETS

    set_repetition_penalty(PRESETS, [PRESET_BASE], args.repetition_penalty)
    run_args = make_run_args(args)

    log_dir = Path(args.resume_dir) if args.resume_dir else Path(args.output_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = log_dir / f"prompts_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    samples = load_dataset_samples(args.dataset, "validation",
                                   n=args.n + args.length_matched_pool_size)
    PromptLogger(jsonl_path, samples, args.n, args.dataset, run_meta(args)).install()
    print(f"[rep_penalty] repetition_penalty={args.repetition_penalty}; prompt log -> {jsonl_path}")
    run_module.mode_experiment(run_args)


if __name__ == "__main__":
    main()
