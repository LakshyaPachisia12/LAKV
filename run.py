"""
LAKV — Main entry point.

Usage:
  python run.py --mode calibrate
      → saves to profiles/run_<timestamp>/

  python run.py --mode sanity --profile_path profiles/run_<timestamp>/qwen_gsm8k.json
      → 3-sample sanity check (Config A vs D)

  python run.py --mode experiment --profile_path profiles/run_<timestamp>/qwen_gsm8k.json
      → full evaluation, results saved to results/run_<timestamp>/
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

# --print_raw_outputs (and some error paths) print raw dataset text, which
# can contain characters outside Windows' default console codepage
# (cp1252) -- without this, a long run can crash on an UnicodeEncodeError
# from a single print() call. See scripts/recursive_poc_check.py and
# scripts/rlm_repl_kv_check.py for the same fix, added after exactly this
# crash killed an unrelated run.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def load_model(model_name: str, device: str, attn_implementation: str = "sdpa"):
    """Load a causal LM in bfloat16.

    sdpa (default) gets PyTorch's fused attention kernel — much faster than
    eager, especially for decode over long KV caches (HotpotQA's contexts are
    1500-2500+ tokens). eager is only needed for calibration, which reads
    output_attentions (sdpa doesn't return attention weight tensors) — see
    mode_calibrate, which requests it explicitly.

    trust_remote_code=False (not True): every model family used in this
    project (Qwen2.5, Mistral, Qwen3) has no `auto_map` in its config and
    was never actually using remote code regardless of this flag -- verified
    directly via AutoConfig before making this change. Phi-3.5-mini-instruct
    is the one exception: it DOES ship custom modeling code via `auto_map`,
    frozen at whatever transformers Cache API existed at its release, which
    breaks against current transformers (calls the since-removed
    DynamicCache.from_legacy_cache). transformers already has native,
    maintained Phi3ForCausalLM support that doesn't have this problem --
    trust_remote_code=True was actively routing around the working
    implementation into the broken frozen one. If a future model genuinely
    needs remote code and lacks native support, that's a case-by-case
    decision, not a blanket default.
    """
    print(f"[run] Loading model: {model_name} (attn_implementation={attn_implementation}) …")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device,
        attn_implementation=attn_implementation,
        trust_remote_code=False,
    )
    model.eval()
    return model, tokenizer


def load_gsm8k(split: str = "test", n: int = None):
    """Return list of {question, answer} dicts from GSM8K."""
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main")
    data = []
    for item in ds[split]:
        answer = item["answer"].split("####")[-1].strip()
        data.append({"question": item["question"], "answer": answer})
    if n is not None:
        data = data[:n]
    return data


def load_hotpotqa(split: str = "validation", n: int = None):
    """Return list of {question, answer} dicts from HotpotQA (distractor config).

    Uses the distractor config: each item already bundles its 10 candidate
    context paragraphs (2 gold + 8 distractors), so no retrieval step is
    needed — same "everything the model needs is in the question field"
    convention as load_gsm8k. HotpotQA has no public-answer test split, so
    default to validation (mirrors load_gsm8k's use of the test split).
    """
    from datasets import load_dataset
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor")
    data = []
    for item in ds[split]:
        titles = item["context"]["title"]
        sentences = item["context"]["sentences"]
        passages = "\n\n".join(
            f"[{t}] " + " ".join(s) for t, s in zip(titles, sentences)
        )
        question = f"Context:\n{passages}\n\nQuestion: {item['question']}"
        data.append({"question": question, "answer": item["answer"]})
    if n is not None:
        data = data[:n]
    return data


def load_2wikimultihopqa(split: str = "validation", n: int = None):
    """Return list of {question, answer} dicts from 2WikiMultihopQA.

    Uses framolfese/2WikiMultihopQA, a repackaging of the original dataset
    (Ho et al., "Constructing a Multi-hop QA Dataset for Comprehensive
    Evaluation of Reasoning Steps", COLING 2020) that deliberately mirrors
    hotpotqa/hotpot_qa's own field layout 1:1 — same
    context.title (List[str]) / context.sentences (List[List[str]]) shape,
    same 10-passage-per-item distractor-style setup (verified directly
    against several real rows before relying on this). This lets the exact
    same passage-formatting logic as load_hotpotqa below apply unchanged —
    deliberately NOT given its own formatting variant, so this benchmark is
    a dataset swap, not a methodology change. 2WikiMultihopQA's own test
    split has no public answers (mirrors HotpotQA's own gap, see
    load_hotpotqa above), so default to validation for the same reason.
    """
    from datasets import load_dataset
    ds = load_dataset("framolfese/2WikiMultihopQA")
    data = []
    for item in ds[split]:
        titles = item["context"]["title"]
        sentences = item["context"]["sentences"]
        passages = "\n\n".join(
            f"[{t}] " + " ".join(s) for t, s in zip(titles, sentences)
        )
        question = f"Context:\n{passages}\n\nQuestion: {item['question']}"
        data.append({"question": question, "answer": item["answer"]})
    if n is not None:
        data = data[:n]
    return data


def load_dataset_samples(dataset: str, split: str, n: int = None):
    """Dispatch to the right loader by dataset name."""
    loaders = {
        "gsm8k": load_gsm8k,
        "hotpotqa": load_hotpotqa,
        "2wikimultihopqa": load_2wikimultihopqa,
    }
    return loaders[dataset](split, n)


def mode_calibrate(args):
    from lakv.calibration_profiler import CalibrationProfiler, plot_signals, plot_score_scatter

    # New timestamped folder for every calibration run. Filename is derived
    # from --model (not hardcoded to "qwen") so calibrating a second model
    # family (see Phase 0b of the research-extensions plan) doesn't produce a
    # misleadingly-named "qwen_*.json" profile for a non-Qwen model.
    profile_dir = Path(args.profile_dir) / f"run_{_timestamp()}"
    profile_dir.mkdir(parents=True, exist_ok=True)
    model_slug = args.model.rstrip("/").split("/")[-1].lower().replace(".", "_")
    profile_path = profile_dir / f"{model_slug}_{args.dataset}.json"
    print(f"[run] Profile will be saved to: {profile_path}")

    model, tokenizer = load_model(args.model, args.device, attn_implementation="eager")
    questions = [e["question"] for e in load_dataset_samples(args.dataset, "train", n=args.n_calibration)]

    profiler = CalibrationProfiler(model, tokenizer, device=args.device)
    profile = profiler.run_calibration(questions, save_path=str(profile_path),
                                       dataset_name=args.dataset)

    plot_signals(profile, str(profile_dir / "layer_signals.png"))
    plot_score_scatter(profile, str(profile_dir / "score_scatter.png"))

    print("\n[run] Tier assignments:")
    for i, t in enumerate(profile.tier_assignment):
        tag = {1: "INT8 (keep)", 2: "INT4 (keep)", 3: "DROP"}[t]
        print(f"  Layer {i:2d}: Tier {t}  \u2192  {tag}")

    print(f'\n[run] Next steps:')
    print(f'  Sanity : python run.py --mode sanity    --dataset {args.dataset} --profile_path "{profile_path}"')
    print(f'  Eval   : python run.py --mode experiment --dataset {args.dataset} --profile_path "{profile_path}"')


def mode_sanity(args):
    from lakv.evaluator import Evaluator
    from lakv.kv_compressor import KVCompressor
    
    if not args.profile_path:
        raise ValueError("--profile_path is required for --mode sanity. "
                         "Run calibrate first and use the printed path.")
                         
    # Run compressor sanity check FIRST before pipeline sanity
    print("Step 0: Verifying KVCompressor before running pipeline...")
    KVCompressor.run_sanity_check(device=args.device)
    print()

    model, tokenizer = load_model(args.model, args.device)
    split = "test" if args.dataset == "gsm8k" else "validation"
    dataset = load_dataset_samples(args.dataset, split, n=3)
    Evaluator(model, tokenizer, device=args.device).run_sanity_check(
        profile_path=args.profile_path, dataset=dataset, arch=args.arch,
        print_raw_outputs=args.print_raw_outputs, dataset_name=args.dataset,
        greedy=args.greedy)


def mode_experiment(args):
    from lakv.evaluator import Evaluator
    if not args.profile_path:
        raise ValueError("--profile_path is required for --mode experiment.")

    if args.resume_dir:
        output_dir = Path(args.resume_dir)
        if not output_dir.exists():
            raise ValueError(f"--resume_dir does not exist: {output_dir}")
        print(f"[run] Resuming run in: {output_dir}")
        resume = True
    else:
        output_dir = Path(args.output_dir) / f"run_{_timestamp()}"
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"[run] Results will be saved to: {output_dir}")
        resume = False

    model, tokenizer = load_model(args.model, args.device)
    split = "test" if args.dataset == "gsm8k" else "validation"

    # A "*_audit_mismatched" config (Phase 1 causal audit) needs held-out
    # examples beyond n_samples to build its KVAuditPool from — see
    # Evaluator.run_experiment's pre-pass, which raises loudly if it doesn't
    # find enough. Load the extra examples here so that never happens.
    from lakv.evaluator import parse_config_variants, DONOR_MODES
    needs_audit_pool = any(parse_config_variants(c)["audit_mode"] in DONOR_MODES for c in args.configs)
    n_to_load = args.n_samples + (args.audit_pool_size if needs_audit_pool else 0)
    dataset = load_dataset_samples(args.dataset, split, n=n_to_load)
    import subprocess, sys
    try:
        git_commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                    text=True, check=True).stdout.strip()
        git_dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                        capture_output=True, text=True).stdout.strip())
    except Exception:
        git_commit, git_dirty = None, None
    run_metadata = {"model": args.model, "dataset": args.dataset, "split": split,
                    "profile_path": args.profile_path, "argv": sys.argv,
                    "git_commit": git_commit, "git_dirty": git_dirty}
    Evaluator(model, tokenizer, device=args.device).run_experiment(
        dataset=dataset,
        profile_path=args.profile_path,
        configs_to_run=args.configs,
        n_samples=args.n_samples,
        output_dir=str(output_dir),
        resume=resume,
        arch=args.arch,
        print_raw_outputs=args.print_raw_outputs,
        dataset_name=args.dataset,
        greedy=args.greedy,
        audit_donor_seed=args.audit_donor_seed,
        measure_cache_reliance=args.measure_cache_reliance,
        audit_pool_size=args.audit_pool_size,
        donor_assignment=args.donor_assignment,
        n_donor_replicates=args.n_donor_replicates,
        audit_pad_len=args.audit_pad_len,
        audit_gap_len=args.audit_gap_len,
        reliance_counterfactual=args.reliance_counterfactual,
        run_metadata=run_metadata,
    )


def main():
    parser = argparse.ArgumentParser(description="LAKV — KV Cache Compression Pipeline")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--task", default="gsm8k")
    parser.add_argument("--dataset", choices=["gsm8k", "hotpotqa", "2wikimultihopqa"], default="gsm8k",
                        help="Which dataset to load for sanity/experiment modes (default: gsm8k). "
                             "Separate from --task, which is only calibration-profile metadata.")
    parser.add_argument("--mode", choices=["calibrate", "sanity", "experiment"],
                        default="calibrate")
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--n_calibration", type=int, default=50)
    parser.add_argument("--configs", nargs="+",
                        default=["single_agent", "A", "B_int8", "B_int4", "C", "D", "E", "E_int8"])
    parser.add_argument("--profile_dir", default="profiles",
                        help="Base dir for calibration profiles (timestamped sub-folder auto-created)")
    parser.add_argument("--profile_path", default=None,
                        help="Explicit path to LayerProfile JSON (required for sanity/experiment)")
    parser.add_argument("--output_dir", default="results",
                        help="Base dir for experiment results (timestamped sub-folder auto-created)")
    parser.add_argument("--resume_dir", default=None,
                        help="Path to an existing run folder to resume (e.g. results/run_20260420_123456)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--arch", choices=["legacy", "two_agent"], default="legacy",
                        help="Architecture mode for multi-agent configs (default: legacy)")
    parser.add_argument("--print_raw_outputs", action="store_true", help="Print raw generated outputs")
    parser.add_argument("--greedy", action="store_true",
                        help="Force do_sample=False on every config. Redundant now that greedy is the "
                             "default (kept as an explicit override / for readability in scripts)")
    parser.add_argument("--measure_cache_reliance", action="store_true",
                        help="For KV-relay configs: per example, also answer WITHOUT the relayed "
                             "cache and record log-prob gain + attention mass on the cache "
                             "(lakv/cache_reliance.py). Adds ~1 generation + 2 scoring passes per example.")
    parser.add_argument("--reliance_counterfactual", choices=["removed", "masked"], default="removed",
                        help="What --measure_cache_reliance compares against: 'removed' (no cache, "
                             "positions from 0; default, unchanged) or 'masked' (cache kept, masked in "
                             "every layer: the exact no-relay counterfactual at the same positions).")
    parser.add_argument("--audit_donor_seed", type=int, default=0,
                        help="Seed for the mismatched-condition donor draw (default 0 reproduces all "
                             "earlier runs). Use 1, 2, ... with separate --output_dir for a "
                             "donor-robustness check.")
    # Phase 1 audit design (2026-11-25, docs/reassessment/PHASE1_PILOT_SPEC.md)
    parser.add_argument("--audit_pool_size", type=int, default=20,
                        help="Held-out donor pool size (items n_samples..n_samples+size-1). Default 20 = legacy.")
    parser.add_argument("--donor_assignment", choices=["legacy", "balanced"], default="legacy",
                        help="legacy: order-dependent rng draw (reproduces old runs). balanced: "
                             "deterministic schedule; same item -> same donor in every donor condition; "
                             "replicate r selected with a config suffix __d<r>.")
    parser.add_argument("--n_donor_replicates", type=int, default=3)
    parser.add_argument("--audit_pad_len", type=int, default=512,
                        help="Zero slots appended by *_audit_real_zero_tail.")
    parser.add_argument("--audit_gap_len", type=int, default=512,
                        help="Position gap used by *_audit_real_pos_gap.")
    args = parser.parse_args()

    if args.mode == "calibrate":
        mode_calibrate(args)
    elif args.mode == "sanity":
        mode_sanity(args)
    elif args.mode == "experiment":
        mode_experiment(args)


if __name__ == "__main__":
    main()
