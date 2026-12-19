"""Run one fan-in condition (B5) on the real fan-in pipeline, protocol v2 on, and log every question.

run_fanin_plan() is what harness/condition_runner.py calls for a plan with layout "fanin". The tests call it directly with
a tiny CPU model. Each log row has the same fields as a chain row (agents, hit_limit_agent0/1/2, score, skip_reason), so
the matrix scripts read both the same way. The three agents are child 0, child 1 and the aggregator.

Wrong arms use donor caches of the 100 held-out questions after the test split, one pool per child index. By default a
donor cache is rebuilt from its token ids when it is needed (lakv/on_demand_pool.py), as in the chain.
"""

import dataclasses
import functools
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

from harness.condition_plan import ConditionPlan
from harness.fanin_arms import fanin_arm
from harness.condition_runner import (
    LIMIT_KEYS, RunContext, append_log, clear_rebuilds, collect_run_info, condition_log_path,
    count_unclosed_thinking_as_limit_hit, donor_pool_dir, hit_token_limit, is_out_of_memory, recorded_rebuilds,
    read_log, result_summary, score_final_answer, stop_token_ids,
)
from lakv.anchor_table import question_key
from lakv.causal_audit import DiskKVAuditPool, DonorUnavailable
from lakv.donor_traces import LengthMatchedSource
from lakv.evaluator import Evaluator
from lakv.mmlu_pro import CHILD_OPTIONS_SYSTEM_PROMPT
from lakv.on_demand_pool import OnDemandDonorPool
from lakv.pool_fingerprint import build_fingerprint, check_pool_fingerprint, digest_texts, write_fingerprint
from lakv.protocol import ProtocolSwitches, resolve_switches
from lakv.recursive_pipeline import RecursiveKVPipeline, RecursivePipelineConfig, load_structured

N_CHILDREN = 2
POOL_FOLDER = Path("fanin") / "length_matched"


def fanin_config(plan: ConditionPlan, switches: ProtocolSwitches, seed: int,
                 donor_source: Optional[object]) -> RecursivePipelineConfig:
    """The pipeline config of one fan-in plan. Every agent gets the plan's token budget."""
    arm = plan.fanin
    task_settings = {}
    if plan.dataset == "mmlupro":
        task_settings = {"task": "options", "child_system_prompt": CHILD_OPTIONS_SYSTEM_PROMPT}
    return RecursivePipelineConfig(
        **task_settings,
        n_children=plan.n_children, return_channel=arm.return_channel,
        child_max_new_tokens=plan.max_new_tokens, aggregator_max_new_tokens=plan.max_new_tokens,
        causal_audit_mode=arm.audit_mode, causal_audit_child_idx=arm.child_idx,
        reverse_child_merge_order=arm.reverse_merge, audit_donor_seed=seed, donor_source=donor_source,
        switches=switches, enable_thinking=plan.thinking)


@functools.lru_cache(maxsize=2)
def load_fanin_data(dataset: str = "hotpotqa") -> List[dict]:
    """HotpotQA (default) or 2WikiMultihopQA validation with the passages kept apart, or MMLU-Pro with its options kept
    apart. The same questions in the same order as the chain's loader."""
    return load_structured(dataset, "validation")


def run_fanin_plan(plan: ConditionPlan, params: Dict[str, object], question_ids: Sequence[int], seed: int,
                   context: RunContext) -> List[dict]:
    """Run and log every question. Returns one result_summary per question, in the order of question_ids.

    context.data holds the structured questions (question, answer, passages)."""
    switches = resolve_switches("v2", {"d4_wording": plan.d4_wording})
    donor_sources = build_donor_sources(plan, switches, question_ids, seed, context)
    donor_source = donor_sources.get("fanin")
    config = fanin_config(plan, switches, seed, donor_source)
    pipe = RecursiveKVPipeline(context.model, context.tokenizer, config, device=context.device)
    run_info = collect_run_info(context.model, switches, pipe)

    saved_children = load_saved_children(plan, question_ids, seed, context) if plan.fanin.uses_saved_children else None
    log_path = condition_log_path(plan, seed, context.log_root)
    results = []
    for qid in question_ids:
        row = run_fanin_question(pipe, plan, context, qid, donor_sources, saved_children)
        row.update(params=params, seed=seed, model=plan.model, **run_info)
        append_log(log_path, row)
        results.append(result_summary(row))
    return results


def load_saved_children(plan: ConditionPlan, question_ids: Sequence[int], seed: int, context: RunContext) -> dict:
    """fanin_text_ids: {qid: the two children's logged agent records} from the real arm of the same cell and settings.

    The children are not generated again, so the stream is exactly the one the real arm's cache stood for. Raises if a
    question has no row in the real log (the arms ran in the wrong order or with other settings). A question the real
    arm skipped has no children, so it maps to None and this arm skips it too."""
    real_plan = dataclasses.replace(plan, config_name="fanin_cache_real", fanin=fanin_arm("real", "cache"))
    path = condition_log_path(real_plan, seed, context.log_root)
    logged = {row["qid"]: row for row in read_log(path)}
    missing = [qid for qid in question_ids if qid not in logged]
    if missing:
        raise RuntimeError(f"run the real arm first, with the same settings: {path} has no row for questions {missing[:5]}")
    return {qid: (saved_child_records(logged[qid]["agents"], plan.n_children) if logged[qid]["skip_reason"] is None
                  else None)
            for qid in question_ids}


def saved_child_records(agents: List[dict], n_children: int) -> List[dict]:
    """The children among a real-arm row's agent records: the records with role "child", at most n_children of them.

    A question with fewer passages than n_children runs with fewer children (e.g. 2 at K = 3 or 4), so its row is
    [child, child, aggregator]. Slicing agents[:n_children] would then pass the real aggregator's record (its prompt and its
    answer) to the merge as a third child; that happened in every K >= 3 replay arm before 2026-12-17 (RESULTS_LOG R-077
    note). Records without a role are taken as children, as the oldest logs have no role field."""
    children = [a for a in agents if a.get("role", "child") == "child"]
    return children[:n_children]


def run_fanin_question(pipe: RecursiveKVPipeline, plan: ConditionPlan, context: RunContext, qid: int,
                       donor_sources: dict, saved_children: Optional[dict] = None) -> dict:
    """Run one question and return its log row. saved_children is set only for fanin_text_ids and the merge arms."""
    sample = context.data[qid]
    question = sample["question"]
    row = {"qid": qid, "config": plan.config_name, "question_key": question_key(question), "question": question,
           "gold": str(sample["answer"]).strip(), "score": None, "predicted": None, "f1": None, "skip_reason": None,
           "audit_logs": [], "agents": []}
    clear_rebuilds(donor_sources)
    started = time.perf_counter()
    result = None
    try:
        if saved_children is None:
            result = pipe.run(question, sample["passages"])
        elif saved_children[qid] is not None and plan.fanin.merge is not None:
            result = pipe.run_merge_from_saved(question, saved_children[qid], plan.fanin.merge, plan.fanin.merge_bias,
                                                reverse_children=plan.fanin.reverse_children, prune=plan.fanin.prune,
                                                prune_frac=plan.fanin.prune_frac,
                                                compression=plan.fanin.compression,
                                                hide_child_sinks=plan.fanin.hide_sinks)
        elif saved_children[qid] is not None and plan.fanin.joint is not None:
            from lakv.fanin_joint import JOINT_LAYOUTS
            result = pipe.run_from_stream_joint(question, saved_children[qid], JOINT_LAYOUTS[plan.fanin.joint])
        elif saved_children[qid] is not None:
            result = pipe.run_from_stream(question, saved_children[qid])
        else:
            row["skip_reason"] = "the real arm skipped this question, so there are no children to stream"
        if result is not None:
            predicted, correct, f1, unclosed = score_final_answer(plan, result.answer, row["gold"])
            row.update(score=int(correct), predicted=predicted, f1=f1, think_unclosed=unclosed,
                       audit_logs=result.audit_logs)
            row["agents"] = result.agents
    except DonorUnavailable as error:
        row["skip_reason"] = f"no donor: {error.reason}"
        row["skip_log"] = error.log
    except RuntimeError as error:   # torch.OutOfMemoryError is a RuntimeError
        if not is_out_of_memory(error):
            raise
        torch.cuda.empty_cache()
        row["skip_reason"] = "out of memory"
    row["wall_time_s"] = time.perf_counter() - started
    row.update(fanin_limit_flags(row["agents"], stop_token_ids(pipe)))
    count_unclosed_thinking_as_limit_hit(row, len(row["agents"]))
    row["donor_rebuilds"] = recorded_rebuilds(donor_sources)
    return row


def fanin_limit_flags(agents: Sequence[dict], stop_ids) -> Dict[str, Optional[bool]]:
    """hit_limit_agent0/1/2 (child 0, child 1, aggregator). None for an agent that did not run."""
    flags: Dict[str, Optional[bool]] = {}
    for index, key in enumerate(LIMIT_KEYS):
        flags[key] = None
        if index < len(agents):
            flags[key] = hit_token_limit(agents[index]["gen_ids"], agents[index]["max_new_tokens"], stop_ids)
    return flags


# ── donors ──────────────────────────────────────────────────────────────────


def build_donor_sources(plan: ConditionPlan, switches: ProtocolSwitches, question_ids: Sequence[int], seed: int,
                        context: RunContext) -> dict:
    """{"fanin": LengthMatchedSource} for a wrong arm, {} otherwise. Its questions never depend on question_ids."""
    if not plan.needs_donor_pool:
        return {}
    donor_ids = range(context.donor_start, context.donor_start + context.donor_count)
    overlap = sorted(set(question_ids) & set(donor_ids))
    if overlap:
        raise ValueError(f"questions {overlap[:5]} are donor questions, so they cannot be scored with a wrong arm")
    pool = open_or_build_pool(plan, switches, seed, context)
    return {"fanin": LengthMatchedSource(pool)}


def new_pool(directory: Path, context: RunContext) -> DiskKVAuditPool:
    if context.pool_kind == "stored":
        return DiskKVAuditPool(directory)
    return OnDemandDonorPool(directory, model=context.model)


def reopen_pool(directory: Path, context: RunContext) -> DiskKVAuditPool:
    if context.pool_kind == "stored":
        return DiskKVAuditPool.open(directory)
    pool = OnDemandDonorPool.open(directory)
    pool.model = context.model
    return pool


def pool_is_complete(pool: DiskKVAuditPool, count: int) -> bool:
    return pool.complete and all(pool.size(child) == count for child in range(N_CHILDREN))


def pool_fingerprint(plan: ConditionPlan, switches: ProtocolSwitches, config: RecursivePipelineConfig,
                     context: RunContext, held: Sequence[dict]) -> dict:
    """What the pool was built from (lakv/pool_fingerprint.py), plus the fan-in settings that change a child's tokens."""
    fingerprint = build_fingerprint(context.model, context.tokenizer, plan.dataset, "fanin", config, switches,
                                    [item["question"] for item in held], len(held),
                                    held_out_start=context.donor_start)
    fingerprint["n_children"] = config.n_children
    fingerprint["child_max_new_tokens"] = config.child_max_new_tokens
    fingerprint["child_prompt_digest"] = digest_texts([config.child_system_prompt])
    return fingerprint


def open_or_build_pool(plan: ConditionPlan, switches: ProtocolSwitches, seed: int, context: RunContext
                       ) -> DiskKVAuditPool:
    """Reuse a complete pool built for this setup, or build one from the held-out questions' children."""
    directory = donor_pool_dir(plan, context.pool_root, context.pool_kind) / POOL_FOLDER
    held = list(context.data[context.donor_start:context.donor_start + context.donor_count])
    if len(held) < context.donor_count:
        raise ValueError(f"the wrong arms need {context.donor_count} donor questions, the data has {len(held)}")
    pre_pass_config = fanin_config(plan, switches, seed, None)
    pre_pass_config.return_channel = "kv"
    pre_pass_config.causal_audit_mode = "none"
    expected = pool_fingerprint(plan, switches, pre_pass_config, context, held)

    pool = reopen_pool(directory, context)
    if pool_is_complete(pool, context.donor_count):
        check_pool_fingerprint(directory, expected)
        return pool
    Evaluator._refuse_to_overwrite_other_setup(directory, expected)
    shutil.rmtree(directory, ignore_errors=True)
    pool = new_pool(directory, context)
    write_fingerprint(directory, expected)
    pre_pass_config.record_audit_pool = pool
    pipe = RecursiveKVPipeline(context.model, context.tokenizer, pre_pass_config, device=context.device)
    for index, item in enumerate(held):
        pipe.run(item["question"], item["passages"])
        if (index + 1) % 10 == 0:
            print(f"  [fan-in pool] {index + 1}/{len(held)}")
    pool.mark_complete()
    return pool

