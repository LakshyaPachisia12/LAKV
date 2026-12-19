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
import json
import subprocess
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

from lakv.protocol import add_protocol_arguments, switches_from_args


def add_penalty_argument(parser) -> None:
    parser.add_argument("--repetition_penalty", type=float, default=None,
                        help="Set the repetition penalty of the chain preset ('A': every A_nopass... arm) for this run. "
                             "Default: not set, the preset's own 1.05. Refused if a config is not built from 'A'.")


def apply_penalty_from_args(args) -> None:
    """--repetition_penalty: check the configs, then set the penalty on the chain preset (before metadata is written)."""
    from lakv.evaluator import PRESETS
    from lakv.penalty_override import apply_repetition_penalty, check_penalty_configs

    value = getattr(args, "repetition_penalty", None)
    check_penalty_configs(getattr(args, "configs", []), value)
    if apply_repetition_penalty(PRESETS, value):
        print(f"[run] repetition_penalty set to {value} on the chain preset 'A'")


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _write_run_metadata(output_dir: Path, args, mode: str = "experiment",
                        filename: str = "run_metadata.json") -> None:
    """Record what was actually run, so a results folder is reproducible
    without having to guess it later. Written for EVERY mode (calibrate,
    sanity, experiment, and resumed experiments under a separate filename),
    not only experiment runs. See lakv/run_metadata.py for the fields: git
    commit + dirty flag, model, dataset/split/n, configs, dtype, attention
    backend, per-config token budgets and repetition_penalty, seeds, profile
    hash, library versions. The model-derived fields (dtype, attention
    backend, model generation_config defaults) are added by the evaluator
    inside experiment_results.json once the model is loaded; this earlier
    file exists so even a run that crashes before finishing has provenance.
    Never raises: provenance must not kill a long run.
    """
    from lakv.run_metadata import collect_run_metadata
    try:
        dataset = getattr(args, "dataset", None)
        metadata = collect_run_metadata(
            mode=mode,
            model_name=getattr(args, "model", None),
            dataset=dataset,
            split=("test" if dataset == "gsm8k" else "validation") if mode != "calibrate" else "train",
            n_samples=(getattr(args, "n_calibration", None) if mode == "calibrate"
                       else getattr(args, "n_samples", None)),
            configs=getattr(args, "configs", None) if mode == "experiment" else None,
            arch=getattr(args, "arch", None),
            greedy=getattr(args, "greedy", None),
            profile_path=getattr(args, "profile_path", None),
            audit_donor_seed=getattr(args, "audit_donor_seed", None),
            extra={"length_matched_pool_size": getattr(args, "length_matched_pool_size", None),
                   "donor_pool_dir": getattr(args, "donor_pool_dir", None),
                   "hide_seed": getattr(args, "hide_seed", None),
                   "protocol_switches": switches_from_args(args).as_dict()},
        )
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / filename, "w") as f:
            json.dump(metadata, f, indent=2, default=str)
        return output_dir / filename
    except Exception as e:
        print(f"[run] WARNING: could not write {filename}: {type(e).__name__}: {e}")
        return None


def _merge_into_json(path, updates: dict) -> None:
    """Add keys to an existing JSON file (used to attach the dataset fingerprint to
    run_metadata.json once the data has been loaded). Never raises."""
    try:
        if path is None:
            return
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data.update(updates)
        Path(path).write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    except Exception as e:
        print(f"[run] WARNING: could not update {path}: {type(e).__name__}: {e}")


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


# Filled by load_hotpotqa(): which HuggingFace data produced this run (fingerprint, cache revision,
# content digests). Written into run_metadata.json / experiment_results.json by mode_experiment.
DATASET_PROVENANCE: dict = {}


def _gold_titles(item):
    """Gold passage titles = the distinct supporting-fact titles (relay-necessity curve,
    lakv/necessity_curve.py). Same field layout in HotpotQA and framolfese/2WikiMultihopQA."""
    sf = item.get("supporting_facts") if hasattr(item, "get") else None
    return list(dict.fromkeys(sf["title"])) if sf else None


def _record_provenance(ds_split, hf_id, config, split, samples):
    """Metadata only: remember which HuggingFace data produced this run (see lakv.run_metadata)."""
    from lakv.run_metadata import dataset_provenance
    DATASET_PROVENANCE.clear()
    DATASET_PROVENANCE.update(dataset_provenance(ds_split, hf_id=hf_id, config=config, split=split, samples=samples))


def load_hotpotqa(split: str = "validation", n: int = None, with_gold_titles: bool = False):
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
        row = {"question": question, "answer": item["answer"]}
        if with_gold_titles:
            row["gold_titles"] = _gold_titles(item)
        data.append(row)
    if n is not None:
        data = data[:n]
    _record_provenance(ds[split], "hotpotqa/hotpot_qa", "distractor", split, data)
    return data


def load_2wikimultihopqa(split: str = "validation", n: int = None, with_gold_titles: bool = False):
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
        row = {"question": question, "answer": item["answer"]}
        if with_gold_titles:
            row["gold_titles"] = _gold_titles(item)
        data.append(row)
    if n is not None:
        data = data[:n]
    _record_provenance(ds[split], "framolfese/2WikiMultihopQA", None, split, data)
    return data


MUSIQUE_HF_ID = "dgslibisey/MuSiQue"
MUSIQUE_ORDER_SEED = 20261207


def musique_items(records, seed: int = MUSIQUE_ORDER_SEED, with_gold_titles: bool = False):
    """MuSiQue-Ans records -> {question, answer, answer_aliases, hops, musique_id[, gold_titles]} in a fixed shuffled order.

    The raw validation split is sorted by hop count (the first 1,252 items are all 2-hop), so taking "the first 300 test
    questions" from it would test 2-hop questions only. The items are shuffled once with a fixed seed so the test (first
    300), donor (next 100) and dev splits each mix 2-, 3- and 4-hop questions in about the dataset's proportions.
    Same context layout as HotpotQA and 2Wiki ("[title] text" paragraphs, then the question), so the HotpotQA prompts
    apply unchanged. Only answerable items are kept (MuSiQue-Ans; the validation split here is all answerable).
    gold_titles: the titles of the supporting paragraphs (for the hidden-gold configs)."""
    import random as _random
    data = []
    for item in records:
        if not item.get("answerable", True):
            continue
        paragraphs = sorted(item["paragraphs"], key=lambda p: p["idx"])
        passages = "\n\n".join(f"[{p['title']}] {p['paragraph_text']}" for p in paragraphs)
        row = {"question": f"Context:\n{passages}\n\nQuestion: {item['question']}", "answer": item["answer"],
               "answer_aliases": list(item.get("answer_aliases") or []),
               "hops": int(str(item["id"]).split("hop")[0]), "musique_id": item["id"]}
        if with_gold_titles:
            row["gold_titles"] = list(dict.fromkeys(p["title"] for p in paragraphs if p["is_supporting"]))
        data.append(row)
    _random.Random(seed).shuffle(data)
    return data


def load_musique(split: str = "validation", n: int = None, with_gold_titles: bool = False):
    """MuSiQue-Ans (Trivedi et al., TACL 2022), the validation split (the test split has no public answers), in a fixed
    shuffled order (see musique_items). Scored with answer_aliases (lakv.evaluator.score_sample)."""
    from datasets import load_dataset
    ds = load_dataset(MUSIQUE_HF_ID)
    data = musique_items(ds[split], with_gold_titles=with_gold_titles)
    if n is not None:
        data = data[:n]
    _record_provenance(ds[split], MUSIQUE_HF_ID, None, split, data)
    return data


def load_quality(split: str = "validation", n: int = None, with_gold_titles: bool = False):
    """QuALITY dev as {question, answer, article_id, split}: test, donor and dev questions in that order, with no article in
    two of them (lakv/quality.py). `split` is ignored: the article split is part of the loader."""
    from lakv.quality import load_quality_items
    data = load_quality_items()
    if n is not None:
        data = data[:n]
    return data


def load_mmlu_pro(split: str = "test", n: int = None):
    """MMLU-Pro, the 10-option items in a fixed shuffled order (lakv/mmlu_pro.py). `split` is ignored: always the test split."""
    from lakv.mmlu_pro import load_chain
    return load_chain(n)


def load_dataset_samples(dataset: str, split: str, n: int = None, with_gold_titles: bool = False):
    """Dispatch to the right loader by dataset name. with_gold_titles (hotpotqa / 2wikimultihopqa only)
    adds a 'gold_titles' key per item, needed by the *_hide<PCT> / *_hidegold<G> configs; default off."""
    loaders = {
        "gsm8k": load_gsm8k,
        "hotpotqa": load_hotpotqa,
        "2wikimultihopqa": load_2wikimultihopqa,
        "musique": load_musique,
        "quality": load_quality,
        "mmlupro": load_mmlu_pro,
    }
    if dataset == "quality":
        return load_quality(split, n)
    if dataset in ("hotpotqa", "2wikimultihopqa", "musique"):
        return loaders[dataset](split, n, with_gold_titles=with_gold_titles)
    return loaders[dataset](split, n)


def mode_calibrate(args):
    from lakv.calibration_profiler import CalibrationProfiler, plot_signals, plot_score_scatter

    # New timestamped folder for every calibration run. Filename is derived
    # from --model (not hardcoded to "qwen") so calibrating a second model
    # family (see Phase 0b of the research-extensions plan) doesn't produce a
    # misleadingly-named "qwen_*.json" profile for a non-Qwen model.
    profile_dir = Path(args.profile_dir) / f"run_{_timestamp()}"
    profile_dir.mkdir(parents=True, exist_ok=True)
    _write_run_metadata(profile_dir, args, mode="calibrate")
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

    _write_run_metadata(Path(args.output_dir) / f"sanity_{_timestamp()}", args, mode="sanity")
    model, tokenizer = load_model(args.model, args.device)
    split = "test" if args.dataset == "gsm8k" else "validation"
    dataset = load_dataset_samples(args.dataset, split, n=3)
    Evaluator(model, tokenizer, device=args.device, switches=switches_from_args(args)).run_sanity_check(
        profile_path=args.profile_path, dataset=dataset, arch=args.arch,
        print_raw_outputs=args.print_raw_outputs, dataset_name=args.dataset,
        greedy=args.greedy)


def mode_experiment(args):
    from lakv.evaluator import Evaluator
    apply_penalty_from_args(args)
    if not args.profile_path:
        raise ValueError("--profile_path is required for --mode experiment.")

    if args.resume_dir:
        output_dir = Path(args.resume_dir)
        if not output_dir.exists():
            raise ValueError(f"--resume_dir does not exist: {output_dir}")
        print(f"[run] Resuming run in: {output_dir}")
        resume = True
        meta_path = _write_run_metadata(output_dir, args, mode="experiment",
                                        filename=f"run_metadata_resume_{_timestamp()}.json")
    else:
        output_dir = Path(args.output_dir) / f"run_{_timestamp()}"
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"[run] Results will be saved to: {output_dir}")
        resume = False
        meta_path = _write_run_metadata(output_dir, args, mode="experiment")

    split = "test" if args.dataset == "gsm8k" else "validation"

    # A "*_audit_mismatched" config (Phase 1 causal audit) needs held-out
    # examples beyond n_samples to build its KVAuditPool from — see
    # Evaluator.run_experiment's pre-pass, which raises loudly if it doesn't
    # find enough. Load the extra examples here so that never happens.
    from lakv.evaluator import AUDIT_MISMATCHED_POOL_SIZE
    from lakv.cache_corruption import split_maskzero
    needs_audit_pool = any(split_maskzero(c)[0].endswith("_audit_mismatched") for c in args.configs)
    # length_matched (matched-donor work, UNTESTED ON GPU) needs a larger
    # held-out pool so a within-5% length match usually exists.
    from lakv.cache_corruption import CONFIG_SUFFIX_RE
    needs_lm_pool = any(c.endswith("_audit_length_matched") or (CONFIG_SUFFIX_RE.search(c) and "_audit_lm_" in c)
                        for c in args.configs)
    n_to_load = args.n_samples + max(
        AUDIT_MISMATCHED_POOL_SIZE if needs_audit_pool else 0,
        args.length_matched_pool_size if needs_lm_pool else 0)
    from lakv.evaluator import AUDIT_MODE_SUFFIXES
    from lakv.necessity_curve import split_hide_suffix, summarize_hiding
    needs_gold = any(split_hide_suffix(c, AUDIT_MODE_SUFFIXES)[1] is not None for c in args.configs)
    dataset = load_dataset_samples(args.dataset, split, n=n_to_load, with_gold_titles=needs_gold)

    # Relay-necessity curve: check every hide config on the CPU BEFORE the model is loaded, so a
    # dataset without gold titles (or a blob that does not split) fails in seconds.
    for cfg in args.configs:
        _core, hspec = split_hide_suffix(cfg, AUDIT_MODE_SUFFIXES)
        if hspec is not None:
            print(f"[run] {cfg}: {summarize_hiding(dataset[:args.n_samples], hspec, args.hide_seed)}")
    provenance = dict(DATASET_PROVENANCE)
    if provenance:
        _merge_into_json(meta_path, {"dataset_provenance": provenance})

    model, tokenizer = load_model(args.model, args.device)
    Evaluator(model, tokenizer, device=args.device, switches=switches_from_args(args)).run_experiment(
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
        length_matched_pool_size=args.length_matched_pool_size,
        donor_pool_dir=args.donor_pool_dir,
        hide_seed=args.hide_seed,
        dataset_provenance=provenance or None,
        pool_hop2_only=getattr(args, "pool_hop2_only", False),
        accept_unfingerprinted_pool=getattr(args, "accept_unfingerprinted_pool", False),
        delete_pool_after_cell=getattr(args, "delete_pool_after_cell", False),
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
    parser.add_argument("--length_matched_pool_size", type=int, default=100,
                        help="Held-out questions whose caches form the disk-backed length_matched pool "
                             "(*_audit_length_matched configs). Default 100: about 94%% of targets have a "
                             "within-5%% donor per hop (82%% at 20).")
    parser.add_argument("--donor_pool_dir", default=None,
                        help="Where the length_matched cache pool and the matched_passages / "
                             "matched_wrong_answer token-id traces are stored (default: <run dir>/audit_pool). "
                             "Point a rerun at an existing dir to reuse donors.")
    parser.add_argument("--pool_hop2_only", action="store_true",
                        help="Store only the hop-2 cache of each length_matched donor chain and slice the hop-1 donor "
                             "out of it (the hop-2 cache starts with the hop-1 cache). About 48%% less pool disk, "
                             "same donor choices, same tensors. See logs/POOL_DISK_OPTIONS.md, option 1.")
    parser.add_argument("--accept_unfingerprinted_pool", action="store_true",
                        help="Reuse a complete length_matched pool that has no fingerprint.json (built before "
                             "fingerprints existed). Without this such a pool is refused; a pool whose fingerprint "
                             "differs from this run's is always refused.")
    parser.add_argument("--delete_pool_after_cell", action="store_true",
                        help="Delete a length_matched pool THIS run built once every config that reads it is saved as "
                             "completed (checked by reading the checkpoint back). A pool reused from an earlier run is "
                             "never deleted. Off by default.")
    parser.add_argument("--hide_seed", type=int, default=0,
                        help="Seed (zlib.crc32) for which passages the *_hide<PCT> / *_hidegold<G> configs hide. "
                             "Identical for the real and dropped arms. Default 0; use 1 for the seed-sensitivity pair.")
    parser.add_argument("--audit_donor_seed", type=int, default=0,
                        help="Seed for the mismatched-condition donor draw (default 0 reproduces all "
                             "earlier runs). Use 1, 2, ... with separate --output_dir for a "
                             "donor-robustness check.")
    add_penalty_argument(parser)
    add_protocol_arguments(parser)
    args = parser.parse_args()

    if args.mode == "calibrate":
        mode_calibrate(args)
    elif args.mode == "sanity":
        mode_sanity(args)
    elif args.mode == "experiment":
        mode_experiment(args)


if __name__ == "__main__":
    main()
