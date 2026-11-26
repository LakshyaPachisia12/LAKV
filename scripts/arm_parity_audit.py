"""Arm-parity audit (docs/ARM_PARITY_RULE.md): writes logs/ARM_PARITY.md and logs/arm_parity.json.

No GPU and no model weights. The chain probe runs the real pipeline code on a tiny random-weight model
with each real tokenizer and chat template (harness/arm_parity.py). RLM facts come from saved transcripts
and the tokenizer. TF32 facts come from the installed torch and a search of the code.

  python scripts/arm_parity_audit.py
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from harness.arm_parity import (  # noqa: E402
    ARM_CONFIGS,
    resized_hop_counts,
    STOP_STEP,
    build_probe_pipeline,
    comparison_across_arms,
    false_claims_for_hop,
    force_stop_at_step,
    make_tiny_model,
    probe_chain_arms,
    special_token_ids,
)
from harness.followup2 import find_line  # noqa: E402
from harness.arm_parity_rlm import (  # noqa: E402
    call_composition,
    delegating_sessions,
    find_precision_setters,
    marker_and_cue_tokens,
    precision_flags,
    sandbox_text_path_use,
)

MODELS = [("Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct"), ("Qwen3-8B", "Qwen/Qwen3-8B"),
          ("Mistral-7B", "mistralai/Mistral-7B-Instruct-v0.3")]
CHAIN_ARMS = ["real", "none", "wrong", "zeroed", "random", "padded"]
RLM_ARMS = [("text", "ladder", "text"), ("real", "ladder", "kv"), ("none", "dropped", "kv_audit_dropped"),
            ("wrong", "lm", "kv_audit_length_matched"), ("zeroed", "ladder", "kv_audit_zeroed"),
            ("random", "ladder", "kv_audit_random"), ("padded", "ladder", "kv_audit_mismatched")]
N_QUESTIONS = 3
N_DONORS = 5
N_RLM_QUESTIONS = 50


# ── models ──────────────────────────────────────────────────────────────────


def load_model_context(model_name: str) -> dict:
    """Real tokenizer and generation config, plus a tiny random model that stops at a fixed decode step."""
    from transformers import AutoTokenizer, GenerationConfig

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    generation_config = GenerationConfig.from_pretrained(model_name)
    eos = generation_config.eos_token_id
    eos_ids = list(eos) if isinstance(eos, (list, tuple)) else [eos]
    model = make_tiny_model(len(tokenizer), eos_ids)
    force_stop_at_step(model, eos_ids[0], STOP_STEP)
    return {"name": model_name, "tokenizer": tokenizer, "model": model, "eos_ids": eos_ids,
            "special": special_token_ids(tokenizer),
            "default_repetition_penalty": getattr(generation_config, "repetition_penalty", None)}


# ── the hidden chain ────────────────────────────────────────────────────────


def system_prompts(context: dict) -> List[str]:
    pipe = build_probe_pipeline(context["model"], context["tokenizer"], ARM_CONFIGS["real"], as_experiment=True)
    return list(pipe.config.system_prompts)


def stop_and_budget_facts(context: dict) -> dict:
    """Stop-token sets of the two decode paths, token budgets and penalty, read from each arm's own pipeline."""
    facts = {"generation_config_stop_ids": sorted(context["eos_ids"]), "arms": {}}
    for arm, config in ARM_CONFIGS.items():
        pipe = build_probe_pipeline(context["model"], context["tokenizer"], config, as_experiment=True)
        facts["arms"][arm] = {"pipeline_stop_ids": sorted(pipe._eos_ids),
                              "intermediate_budget": pipe.config.intermediate_max_new_tokens,
                              "final_budget": pipe.config.final_max_new_tokens,
                              "repetition_penalty": pipe.config.generation_kwargs.get("repetition_penalty"),
                              "do_sample": pipe.config.generation_kwargs.get("do_sample")}
    return facts


def prompt_ids_identical(probes: Dict[str, List[dict]], question_index: int, hop_position: int) -> bool:
    chosen = {arm: runs[question_index] for arm, runs in probes.items()}
    result = comparison_across_arms(chosen, lambda p: p["hops"][hop_position]["receiver_prompt_ids"])
    return bool(result["all_equal"])


def chain_findings(context: dict, questions: List[str], donors: List[str]) -> dict:
    probes = probe_chain_arms(context["model"], context["tokenizer"], context["special"], questions, donors)
    prompts = system_prompts(context)
    identical = []
    for question_index in range(len(questions)):
        for hop_position in range(2):
            identical.append(prompt_ids_identical(probes, question_index, hop_position))
    false_claims = {}
    for arm in CHAIN_ARMS:
        false_claims[arm] = [len(false_claims_for_hop(hop, prompts)) for hop in probes[arm][0]["hops"]]
    stops = stop_and_budget_facts(context)
    return {"probes": probes, "receiver_prompts_identical_across_arms": all(identical),
            "false_claims_per_hop": false_claims, "stops": stops,
            "stop_sets_equal": all(v["pipeline_stop_ids"] == stops["generation_config_stop_ids"]
                                   for v in stops["arms"].values()),
            "default_repetition_penalty": context["default_repetition_penalty"]}


def a1_text_arm_bos(context: dict, question: str) -> dict:
    """BOS count and positions in the A1 text arm's receiver input, built by A1's own run_text_chain."""
    import a1_cache_equals_text as a1
    from harness.a1_checks import cache_token_stream

    pipe = build_probe_pipeline(context["model"], context["tokenizer"], ARM_CONFIGS["real"])
    hops = a1.run_text_chain(pipe, question, None)
    bos_id = context["special"].get("<s>")
    rows = []
    for hop in range(1, len(hops)):
        full = cache_token_stream(hops, hop) + hops[hop]["prompt_ids"]
        where = [i for i, token in enumerate(full) if bos_id is not None and token == bos_id]
        rows.append({"hop": hop, "input_len": len(full), "bos_positions": where})
    return {"hops": rows, "has_bos_token": bos_id is not None}


# ── RLM ─────────────────────────────────────────────────────────────────────


def load_rlm_arm_records(timeout_audit_module, lm_archive: str) -> Dict[str, List[dict]]:
    sources = timeout_audit_module.load_sources(lm_archive)
    arms = {}
    for arm, source, channel in RLM_ARMS:
        arms[arm] = [r for r in sources[source][channel] if r["idx"] < N_RLM_QUESTIONS]
    return arms


def rlm_findings(arm_records: Dict[str, List[dict]], tokenizers: Dict[str, object]) -> dict:
    qwen = tokenizers["Qwen2.5-7B"]
    marker_cue = {name: marker_and_cue_tokens(tok) for name, tok in tokenizers.items()}
    sessions = delegating_sessions(arm_records["real"], 3)
    compositions = []
    for session in sessions:
        idx = session["idx"]
        for arm, records in arm_records.items():
            record = next((r for r in records if r["idx"] == idx), None)
            if record is None or not record.get("child_texts"):
                continue
            logs = record.get("audit_logs") or []
            entry = call_composition(arm, qwen, record["child_texts"][0], logs[0] if logs else None,
                                     marker_cue["Qwen2.5-7B"])
            entry["idx"] = idx
            compositions.append(entry)
    return {"marker_and_cue": marker_cue, "session_indices": [s["idx"] for s in sessions],
            "line_refs": rlm_line_refs(),
            "compositions": compositions,
            "sandbox_path": {arm: sandbox_text_path_use(records) for arm, records in arm_records.items()},
            "first_sessions_without_delegation": [
                r["idx"] for r in arm_records["real"][:3] if r.get("llm_query_calls", 0) == 0]}


# ── text relay, length-matched arm, precision ───────────────────────────────


def text_relay_findings(contexts: Dict[str, dict]) -> dict:
    from lakv_v2.pipeline.text_agent import TextAgentPipelineConfig

    config = TextAgentPipelineConfig()
    per_model = {}
    for name, context in contexts.items():
        default = context["default_repetition_penalty"]
        per_model[name] = {"text_relay_effective_repetition_penalty": default if default is not None else 1.0,
                           "kv_arms_repetition_penalty": 1.05}
    return {"text_agent_final_budget": config.final_max_new_tokens,
            "text_agent_intermediate_budget": config.intermediate_max_new_tokens,
            "kv_arms_final_budget": 512, "per_model": per_model}


def median_of(values: List[float]) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def headline_paired_n(path: Path) -> List[int]:
    """Paired n of every headline cell, read from the generated logs/audit_headline_cells.json."""
    reports = json.loads(path.read_text(encoding="utf-8"))
    return [report["paired"]["paired_n"] for report in reports]


def padded_saved_run_counts(results_file: Path) -> Dict[str, int]:
    """Resized-hop counts of the padded ('mismatched') arm in a saved run."""
    data = json.loads(results_file.read_text(encoding="utf-8"))
    return resized_hop_counts(data["A_nopass_audit_mismatched"]["per_sample"])


def rlm_line_refs() -> Dict[str, str]:
    """Where lakv/rlm_repl_kv.py overwrites the pending child cache, splices it, and drops stdout."""
    source = (REPO / "lakv" / "rlm_repl_kv.py").read_text(encoding="utf-8")
    overwrite = find_line(source, 'pending_child_kv["kv"] = kv_tuple')
    branch = find_line(source, 'elif self.return_channel == "kv" and pending_child_kv["kv"] is not None:')
    stdout = find_line(source, 'kv, next_logits = self._extend_text(kv, f"[stdout]')
    return {"splice_branch": (f"lakv/rlm_repl_kv.py line {overwrite}: each call overwrites the pending cache; line {branch}: "
                              f"a turn with a pending cache takes the splice branch and never shows stdout; line {stdout}: "
                              "the stdout branch used by the text arm")}


def length_matched_findings(cells: List[dict], load_arm) -> List[dict]:
    rows = []
    for cell in cells:
        arm = load_arm(cell["arms"]["wrong"])
        ratios = []
        targets = []
        n_skipped = 0
        for sample in arm["per_sample"]:
            logs = sample.get("audit_logs") or []
            if any(log.get("skipped") for log in logs):
                n_skipped += 1
            for log in logs:
                if log.get("len_ratio") is not None:
                    ratios.append(log["len_ratio"])
                if log.get("target_cache_len") is not None:
                    targets.append(log["target_cache_len"])
        rows.append({"cell": cell["name"], "n": len(arm["per_sample"]), "n_skipped": n_skipped,
                     "ratio_min": min(ratios) if ratios else None, "ratio_max": max(ratios) if ratios else None,
                     "target_len_median": median_of(targets)})
    return rows


def precision_findings() -> dict:
    import os

    import accelerate
    import torch
    import transformers

    roots = [REPO / "lakv", REPO / "lakv_v2", REPO / "harness" / "a1_checks.py", REPO / "run.py",
             REPO / "scripts" / "a1_cache_equals_text.py"]   # the A1 script's own import chain
    packages = [Path(transformers.__file__).parent, Path(accelerate.__file__).parent]
    package_hits = [dict(hit, file=str(Path(hit["file"]).relative_to(packages[0].parent)))
                    for hit in find_precision_setters(packages, suffixes=(".py",))]
    callers = enable_tf32_callers(packages[0])
    return {"torch": torch.__version__, "cuda_available_in_this_shell": torch.cuda.is_available(),
            "flags": precision_flags(torch),
            "environment": {name: os.environ.get(name) for name in ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
                                                                    "NVIDIA_TF32_OVERRIDE")},
            "repo_setters": find_precision_setters(roots), "package_setters": package_hits,
            "enable_tf32_callers": callers}


def enable_tf32_callers(transformers_dir: Path) -> List[str]:
    callers = []
    for path in sorted(transformers_dir.rglob("*.py")):
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            if "enable_tf32(" in line and "def enable_tf32" not in line:
                callers.append(f"{path.relative_to(transformers_dir.parent)}:{number}")
    return callers


def main():
    import audit_logs
    import timeout_audit
    from run import load_dataset_samples

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out_dir", default="logs")
    args = parser.parse_args()
    out_dir = REPO / args.out_dir
    out_md, out_json = out_dir / "ARM_PARITY.md", out_dir / "arm_parity.json"
    for path in (out_md, out_json):
        if path.exists():
            raise SystemExit(f"{path} exists; not overwriting")

    samples = load_dataset_samples("hotpotqa", "validation", n=N_QUESTIONS + N_DONORS)
    questions = [s["question"] for s in samples[:N_QUESTIONS]]
    donors = [s["question"] for s in samples[N_QUESTIONS:]]
    contexts = {label: load_model_context(name) for label, name in MODELS}
    chain = {label: chain_findings(context, questions, donors) for label, context in contexts.items()}
    mistral_text_arm = a1_text_arm_bos(contexts["Mistral-7B"], questions[0])

    arm_records = load_rlm_arm_records(timeout_audit, timeout_audit.LM_ARCHIVE_DEFAULT)
    rlm = rlm_findings(arm_records, {label: c["tokenizer"] for label, c in contexts.items()})
    manifest = json.loads((REPO / "configs" / "headline_cells.json").read_text(encoding="utf-8"))
    findings = {"chain": chain, "mistral_a1_text_arm": mistral_text_arm, "rlm": rlm,
                "text_relay": text_relay_findings(contexts),
                "length_matched": length_matched_findings(manifest["cells"], audit_logs.load_arm),
                "precision": precision_findings(), "cell_names": [c["name"] for c in manifest["cells"]],
                "headline_paired_n": headline_paired_n(REPO / "logs" / "audit_headline_cells.json"),
                "padded_saved_run": padded_saved_run_counts(
                    REPO / "results" / "run_20261011_122408" / "experiment_results.json")}

    serializable = json.loads(json.dumps(strip_ids(findings), default=str))
    out_json.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    from arm_parity_report import render_report
    out_md.write_text(render_report(findings), encoding="utf-8")
    print(f"wrote {out_md} and {out_json}")


def strip_ids(value):
    """Drop the large token-id lists before saving JSON."""
    if isinstance(value, dict):
        return {k: strip_ids(v) for k, v in value.items() if k not in ("receiver_prompt_ids", "hop_records",
                                                                       "hop0_prompt_ids")}
    if isinstance(value, list):
        return [strip_ids(v) for v in value]
    return value


if __name__ == "__main__":
    main()
