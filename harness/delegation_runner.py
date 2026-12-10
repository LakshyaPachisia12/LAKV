"""Run one delegation condition (the RLM root with sub-calls) on the real RLM+KV session, protocol v2 on, and log every question.

run_delegation_plan() is what harness/condition_runner.py calls for a plan with layout "delegation". The tests call it with a
tiny CPU model. Each log row has the fields of a chain row (agents, hit_limit_agent0/1/2, score, skip_reason) and also the
session's full trace: every token the root was given and generated, and every sub-call's prompt, in order.

Switches under v2 for this layout: D5 (no cue after a splice), D10 (llm_query returns a placeholder in the kv channels), D11
(seeded noise), D4 (the root prompt gets a neutral sentence that is true in every arm). D1, D3 and D7 do not apply: the root
decodes token by token with its own session-wide penalty, which PROTOCOL_V2.md leaves unchanged.

max_new_tokens is the budget of every root turn and every sub-call. A session has at most MAX_TURNS root turns.

Wrong arms use answer regions of the held-out questions (300 to 399), stored on disk: an answer region is a few MB, so there is
no on-demand rebuild for this layout.

hit_limit_agent0: the root ran out of turns without answering, or one of its turns used its whole token budget.
hit_limit_agent1: a sub-call used its whole token budget (None when the root made no sub-call). hit_limit_agent2: always None.
"""

import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

import torch

from harness.condition_plan import ConditionPlan
from harness.determinism import determinism_settings
from harness.condition_runner import (
    LIMIT_KEYS, RunContext, append_log, code_versions, condition_log_path, donor_pool_dir, is_out_of_memory,
    result_summary,
)
from lakv.anchor_table import question_key
from lakv.causal_audit import DiskAnswerRegionPool, DonorUnavailable
from lakv.donor_traces import AnswerRegionSource
from lakv.evaluator import Evaluator, score_sample
from lakv.pool_fingerprint import build_fingerprint, check_pool_fingerprint, digest_texts, write_fingerprint
from lakv.protocol import ProtocolSwitches, resolve_switches
from lakv.necessity_curve import gold_indices
from lakv.rlm_repl_kv import RLMKVSession, root_system_prompt
from lakv.run_metadata import model_info

MAX_TURNS = 10
MAX_TURNS_V2 = 20          # layout delegation_v2 (docs/rlm_v2_plan.md)
POOL_FOLDER = Path("delegation") / "length_matched"
POOL_FOLDER_V2 = Path("delegation_v2") / "length_matched"
GENERATION = {"do_sample": False, "repetition_penalty": 1.05}   # fixed inside lakv/rlm_repl_kv.py


def is_v2(plan: ConditionPlan) -> bool:
    return plan.layout == "delegation_v2"


def load_delegation_v2_data(dataset: str = "hotpotqa") -> List[dict]:
    """The fan-in loader's questions (same order), each with `gold_passages`: the passages of the supporting-fact titles."""
    from datasets import load_dataset
    from harness.fanin_runner import load_fanin_data
    if dataset == "2wikimultihopqa":
        items = load_dataset("framolfese/2WikiMultihopQA")["validation"]
    else:
        items = load_dataset("hotpotqa/hotpot_qa", "distractor")["validation"]
    data = load_fanin_data(dataset)
    for sample, item in zip(data, items):
        sample["gold_passages"] = gold_passages(sample["passages"], list(dict.fromkeys(item["supporting_facts"]["title"])))
    return data


def gold_passages(passages: Sequence[str], gold_titles: Sequence[str]) -> List[str]:
    """The passages whose '[Title] ' prefix is a gold title, in passage order. Fails if a title matches no passage."""
    return [passages[i] for i in gold_indices(passages, gold_titles)]


def run_session(session: RLMKVSession, plan: ConditionPlan, sample: dict):
    """One session of a sample. Delegation v2 hands the sub-agent the sample's gold passages."""
    return session.run(sample["question"], sample["passages"], gold_passages=sample["gold_passages"] if is_v2(plan) else None)


def make_session(plan: ConditionPlan, switches: ProtocolSwitches, seed: int, context: RunContext,
                 donor_source: Optional[object], pre_pass_pool: Optional[object] = None) -> RLMKVSession:
    """The session of one plan. Every root turn and sub-call gets the plan's token budget.

    pre_pass_pool: build the session of the donor pre-pass instead: the kv channel, no audit, recording answer regions."""
    arm = plan.delegation
    pre_pass = pre_pass_pool is not None
    return RLMKVSession(
        context.model, context.tokenizer, device=context.device,
        return_channel="kv" if pre_pass else arm.return_channel, max_turns=MAX_TURNS_V2 if is_v2(plan) else MAX_TURNS,
        child_max_new_tokens=plan.max_new_tokens, root_max_new_tokens=plan.max_new_tokens,
        causal_audit_mode="none" if pre_pass else arm.audit_mode, record_audit_pool=pre_pass_pool,
        donor_source=None if pre_pass else donor_source, audit_donor_seed=seed,
        cue_variant=switches.rlm_cue, fix_d10=switches.fix_d10, fix_d11=switches.fix_d11,
        prompt_wording=plan.d4_wording, record_trace=True, delegation_v2=is_v2(plan),
        splice_prefix=False if pre_pass else arm.splice_prefix, text_bare=False if pre_pass else arm.text_bare,
        splice_context=False if pre_pass else arm.splice_context,
        splice_sinks_only=False if pre_pass else arm.splice_sinks_only,
        splice_top_ctx=False if pre_pass else arm.splice_top_ctx)


def run_delegation_plan(plan: ConditionPlan, params: Dict[str, object], question_ids: Sequence[int], seed: int,
                        context: RunContext) -> List[dict]:
    """Run and log every question. Returns one result_summary per question, in the order of question_ids.

    context.data holds the structured questions (question, answer, passages)."""
    switches = resolve_switches("v2", {"d4_wording": plan.d4_wording})
    donor_source = build_donor_source(plan, switches, question_ids, seed, context)
    session = make_session(plan, switches, seed, context, donor_source)
    run_info = collect_delegation_run_info(context, switches)

    log_path = condition_log_path(plan, seed, context.log_root)
    results = []
    for qid in question_ids:
        row = run_delegation_question(session, plan, context, qid)
        row.update(params=params, seed=seed, model=plan.model, **run_info)
        append_log(log_path, row)
        results.append(result_summary(row))
    return results


def run_delegation_question(session: RLMKVSession, plan: ConditionPlan, context: RunContext, qid: int) -> dict:
    """Run one question and return its log row."""
    sample = context.data[qid]
    question = sample["question"]
    row = {"qid": qid, "config": plan.config_name, "question_key": question_key(question), "question": question,
           "gold": str(sample["answer"]).strip(), "score": None, "predicted": None, "f1": None, "skip_reason": None,
           "audit_logs": [], "agents": [], "trace": []}
    started = time.perf_counter()
    result = None
    try:
        result = run_session(session, plan, sample)
        row.update(score_session(plan, result, row["gold"]))
        row.update(hit_max_turns=result.hit_max_turns, llm_query_calls=result.llm_query_calls,
                   nudged_llm_query=result.nudged_llm_query,
                   turn_texts=result.turn_texts, child_texts=result.child_texts, audit_logs=result.audit_logs,
                   trace=result.trace, agents=agent_entries(result.trace, result.answer))
    except DonorUnavailable as error:
        row["skip_reason"] = f"no donor: {error.reason}"
        row["skip_log"] = error.log
    except RuntimeError as error:   # torch.OutOfMemoryError is a RuntimeError
        if not is_out_of_memory(error):
            raise
        torch.cuda.empty_cache()
        row["skip_reason"] = "out of memory"
    row["wall_time_s"] = time.perf_counter() - started
    row.update(delegation_limit_flags(result))
    return row


def score_session(plan: ConditionPlan, result, gold: str) -> dict:
    """score, predicted and f1 of a finished session. A session that ran out of turns has no answer: wrong."""
    if result.hit_max_turns:
        return {"score": 0, "predicted": None, "f1": 0.0}
    predicted, correct, f1 = score_sample(plan.dataset, result.answer or "", gold)
    return {"score": int(correct), "predicted": predicted, "f1": f1}


def trace_entries(trace: Sequence[dict], kind: str) -> List[dict]:
    return [entry for entry in trace if entry["kind"] == kind]


def agent_entries(trace: Sequence[dict], answer: Optional[str]) -> List[dict]:
    """Agent 0 is the root (its first prompt, and its final answer as output); agents 1, 2, ... are the sub-calls in order.
    The trace has every other token the root saw."""
    root = trace_entries(trace, "root_prompt")[0]
    entries = [{"agent": 0, "role": "root", "prompt": root["text"], "prompt_ids": root["ids"], "output": answer,
                "relayed_cache_len": 0}]
    for index, call in enumerate(trace_entries(trace, "child_call"), start=1):
        entries.append({"agent": index, "role": "child", "prompt": call["prompt"], "prompt_ids": call["prompt_ids"],
                        "gen_ids": call["gen_ids"], "output": call["output"], "max_new_tokens": call["max_new_tokens"],
                        "relayed_cache_len": 0})
    return entries


def delegation_limit_flags(result) -> Dict[str, Optional[bool]]:
    """hit_limit_agent0/1/2 (see the module docstring). All None for a session that did not run."""
    flags: Dict[str, Optional[bool]] = {key: None for key in LIMIT_KEYS}
    if result is None:
        return flags
    root_turn_hit = any(entry["hit_limit"] for entry in trace_entries(result.trace, "root_generated"))
    flags["hit_limit_agent0"] = bool(result.hit_max_turns or root_turn_hit)
    calls = trace_entries(result.trace, "child_call")
    if calls:
        flags["hit_limit_agent1"] = any(call["hit_limit"] for call in calls)
    return flags


def collect_delegation_run_info(context: RunContext, switches: ProtocolSwitches) -> dict:
    """What produced the rows: versions, git commit, protocol switches, decoding and model settings."""
    return {"protocol": "v2", "switches": switches.as_dict(), "generation": dict(GENERATION),
            "model_info": model_info(context.model), "determinism": determinism_settings(),
            **code_versions()}


# ── donors ──────────────────────────────────────────────────────────────────


def build_donor_source(plan: ConditionPlan, switches: ProtocolSwitches, question_ids: Sequence[int], seed: int,
                       context: RunContext) -> Optional[AnswerRegionSource]:
    """The wrong arm's donor source, or None for the other arms. Its questions never depend on question_ids."""
    if not plan.needs_donor_pool:
        return None
    donor_ids = range(context.donor_start, context.donor_start + context.donor_count)
    overlap = sorted(set(question_ids) & set(donor_ids))
    if overlap:
        raise ValueError(f"questions {overlap[:5]} are donor questions, so they cannot be scored with a wrong arm")
    return AnswerRegionSource(open_or_build_pool(plan, switches, seed, context))


def pool_fingerprint(plan: ConditionPlan, switches: ProtocolSwitches, context: RunContext, held: Sequence[dict]) -> dict:
    """What the pool was built from (lakv/pool_fingerprint.py), plus the session settings that change a donor's tokens."""
    config = SimpleNamespace(generation_kwargs=GENERATION)
    fingerprint = build_fingerprint(context.model, context.tokenizer, plan.dataset, plan.layout, config, switches,
                                    [item["question"] for item in held], len(held), held_out_start=context.donor_start)
    fingerprint["root_and_child_max_new_tokens"] = plan.max_new_tokens
    fingerprint["max_turns"] = MAX_TURNS_V2 if is_v2(plan) else MAX_TURNS
    fingerprint["root_prompt_digest"] = digest_texts([root_system_prompt(plan.d4_wording, is_v2(plan))])
    fingerprint["rlm_cue"] = switches.rlm_cue
    return fingerprint


def open_or_build_pool(plan: ConditionPlan, switches: ProtocolSwitches, seed: int, context: RunContext
                       ) -> DiskAnswerRegionPool:
    """Reuse a complete pool built for this setup, or run the held-out questions and keep each sub-call's answer region."""
    directory = donor_pool_dir(plan, context.pool_root, "stored") / (POOL_FOLDER_V2 if is_v2(plan) else POOL_FOLDER)
    held = list(context.data[context.donor_start:context.donor_start + context.donor_count])
    if len(held) < context.donor_count:
        raise ValueError(f"the wrong arm needs {context.donor_count} donor questions, the data has {len(held)}")
    expected = pool_fingerprint(plan, switches, context, held)

    pool = DiskAnswerRegionPool.open(directory)
    if pool.complete:
        check_pool_fingerprint(directory, expected)
        return pool
    Evaluator._refuse_to_overwrite_other_setup(directory, expected)
    shutil.rmtree(directory, ignore_errors=True)
    pool = DiskAnswerRegionPool(directory)
    write_fingerprint(directory, expected)
    session = make_session(plan, switches, seed, context, None, pre_pass_pool=pool)
    for index, item in enumerate(held):
        run_session(session, plan, item)
        if (index + 1) % 10 == 0:
            print(f"  [delegation pool] {index + 1}/{len(held)} sessions, {pool.size(0)} answer regions")
    pool.mark_complete()
    return pool
