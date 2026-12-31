"""Run one condition of the search kit on the real pipelines, protocol v2 on, and log every question.

run_on_real_harness() is what search/hp_common.py::run_condition calls. It loads the model and the data, then
calls run_plan(), which tests call directly with a tiny CPU model.

Scores are 1 or 0. A question that could not be scored is None, never 0: no length-matched donor within 5%, or
out of memory. The reason is in the log.

Callers pass questions in chunks and may resume, so nothing may depend on the chunk:
- donors always come from the same held-out questions (the 100 after the test split);
- the donor draw is seeded again for every question.

Donor caches are rebuilt on demand by default (lakv/on_demand_pool.py). LAKV_DONOR_POOL=stored keeps them on disk
instead. delete_donor_pools() removes both kinds; the matrix and grid scripts call it when a cell or grid is done.
"""

import functools
import gc
import hashlib
import json
import os
import random
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

from harness.arm_parity import HopIds
from harness.condition_plan import CACHE_ARM_SUFFIX, ConditionPlan, make_plan
from harness.determinism import determinism_settings, enable_deterministic
from harness.thinking import text_to_score
from lakv.anchor_table import question_key
from lakv.b1 import DonorRecordStore, split_text_stream
from lakv.cache_corruption import stable_seed
from lakv.causal_audit import DonorUnavailable
from lakv.evaluator import AUDIT_MODE_SUFFIXES, Evaluator, score_sample
from lakv.necessity_curve import make_receiver_question, split_hide_suffix
from lakv.on_demand_pool import OnDemandDonorPool
from lakv.pipeline import POSITION_INDEPENDENT_ROPE_TYPES
from lakv.pool_cleanup import delete_pool_directory
from lakv.protocol import ProtocolSwitches, resolve_switches
from lakv.run_metadata import git_info, library_versions, model_info

ROOT = Path(__file__).resolve().parent.parent
LOG_ROOT = ROOT / "logs" / "run_condition"
# Stored pools are large (logs/POOL_DISK_OPTIONS.md). Set LAKV_POOL_DIR to keep pools on another drive.
POOL_ROOT = Path(os.environ.get("LAKV_POOL_DIR", str(ROOT / "results" / "matrix_pools")))
LIMIT_KEYS = ("hit_limit_agent0", "hit_limit_agent1", "hit_limit_agent2")
DONOR_POOL_KINDS = ("on_demand", "stored")
DONOR_START = 300   # the first question after the test split (TEST_SIZE in search/hp_common.py)
DONOR_COUNT = 100
SPLITS = {"hotpotqa": "validation", "2wikimultihopqa": "validation", "quality": "validation", "gsm8k": "test",
          "musique": "validation", "mmlupro": "test"}

_loaded: Dict[str, object] = {"name": None, "model": None, "tokenizer": None}


@dataclass
class RunContext:
    """Everything run_plan needs besides the plan: the model, the data and where files go."""
    model: object
    tokenizer: object
    data: Sequence[dict]
    device: str = "cuda"
    log_root: Path = LOG_ROOT
    pool_root: Path = POOL_ROOT
    donor_start: int = DONOR_START
    donor_count: int = DONOR_COUNT
    pool_kind: str = "on_demand"


class FixedBudgetEvaluator(Evaluator):
    """An Evaluator whose pipelines, donor pre-pass included, give every agent the same token budget, and whose
    donor pools are on-demand or stored."""

    def __init__(self, model, tokenizer, device: str, switches: ProtocolSwitches, max_new_tokens: int,
                 pool_kind: str = "on_demand", thinking: bool = False):
        super().__init__(model, tokenizer, device=device, switches=switches)
        self.max_new_tokens = max_new_tokens
        self.pool_kind = pool_kind
        self.thinking = thinking

    def _open_donor_pool(self, directory):
        if self.pool_kind == "stored":
            return super()._open_donor_pool(directory)
        pool = OnDemandDonorPool.open(directory)
        pool.model = self.model
        return pool

    def _new_donor_pool(self, directory, hop2_only: bool):
        if self.pool_kind == "stored":
            return super()._new_donor_pool(directory, hop2_only)
        return OnDemandDonorPool(directory, model=self.model)

    def _build_pipeline(self, *args, **kwargs):
        pipe, kind = super()._build_pipeline(*args, **kwargs)
        pipe.config.intermediate_max_new_tokens = self.max_new_tokens
        pipe.config.final_max_new_tokens = self.max_new_tokens
        pipe.config.enable_thinking = self.thinking
        return pipe, kind


class HopRecorder(HopIds):
    """HopIds that also keeps the final agent's generated ids, so its token limit can be checked."""

    def _final(self, input_ids, injected_kv_tuple=None, **kwargs):
        result = super()._final(input_ids, injected_kv_tuple, **kwargs)
        self.hops[-1]["gen_ids"] = list(self.pipe._last_generated_ids)
        return result


# ── loading ─────────────────────────────────────────────────────────────────


def run_on_real_harness(params: Dict[str, object], question_ids: Sequence[int], seed: int) -> List[dict]:
    """One result per question: its score and hit_limit_agent0/1/2 (see result_summary)."""
    plan = make_plan(params)   # raises before anything is loaded
    enable_deterministic()     # every layout, before the model is loaded
    model, tokenizer = load_model_once(plan.model)
    if plan.layout == "fanin":
        from harness.fanin_runner import load_fanin_data, run_fanin_plan
        context = RunContext(model=model, tokenizer=tokenizer, data=load_fanin_data(plan.dataset), pool_kind=donor_pool_kind())
        return run_fanin_plan(plan, params, question_ids, seed, context)
    if plan.layout in ("delegation", "delegation_v2"):
        from harness.delegation_runner import load_delegation_v2_data, run_delegation_plan
        from harness.fanin_runner import load_fanin_data
        data = load_delegation_v2_data(plan.dataset) if plan.layout == "delegation_v2" else load_fanin_data(plan.dataset)
        context = RunContext(model=model, tokenizer=tokenizer, data=data, pool_kind=donor_pool_kind())
        return run_delegation_plan(plan, params, question_ids, seed, context)
    context = RunContext(model=model, tokenizer=tokenizer, data=load_data(plan.dataset),
                         pool_kind=donor_pool_kind())
    return run_plan(plan, params, question_ids, seed, context)


def check_rope_type(config) -> None:
    """Refuse a model whose RoPE uses the manual decode loop: D3 would relay a wrong token stream.

    llama3 is fine: it uses generate() like the default type (LAKVPipeline._uses_nondefault_rope_scaling)."""
    rope = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
    rope_type = rope.get("rope_type", rope.get("type", "default"))
    if rope_type not in POSITION_INDEPENDENT_ROPE_TYPES:
        raise NotImplementedError(f"RoPE type {rope_type!r} uses the manual decode loop, which D3 does not support")


def load_model_once(name: str):
    """Load a model, or reuse it if it is already loaded. Only one model is kept in memory."""
    if _loaded["name"] == name:
        return _loaded["model"], _loaded["tokenizer"]
    from transformers import AutoConfig
    from run import load_model

    check_rope_type(AutoConfig.from_pretrained(name))   # before any weights are loaded
    _loaded.update(name=None, model=None, tokenizer=None)
    gc.collect()
    torch.cuda.empty_cache()
    model, tokenizer = load_model(name, "cuda")
    _loaded.update(name=name, model=model, tokenizer=tokenizer)
    return model, tokenizer


@functools.lru_cache(maxsize=2)
def load_data(dataset: str) -> List[dict]:
    from run import load_dataset_samples
    return load_dataset_samples(dataset, SPLITS[dataset], with_gold_titles=True)


# ── running ─────────────────────────────────────────────────────────────────


def run_plan(plan: ConditionPlan, params: Dict[str, object], question_ids: Sequence[int], seed: int,
             context: RunContext) -> List[dict]:
    """Run and log every question. Returns one result_summary per question, in the order of question_ids."""
    switches = resolve_switches("v2", {"d4_wording": plan.d4_wording, "b1": plan.b1})
    evaluator = FixedBudgetEvaluator(context.model, context.tokenizer, context.device, switches, plan.max_new_tokens,
                                     context.pool_kind, plan.thinking)
    evaluator._audit_donor_seed = seed

    donor_sources = build_donor_sources(evaluator, plan, question_ids, seed, context)
    pipe, _kind = evaluator._build_pipeline(plan.config_name, None, dataset=plan.dataset, greedy=True,
                                            donor_sources=donor_sources)
    apply_plan_overrides(pipe, plan, context.model)   # the scored pipeline only: donor chains stay standard
    recorder = install_hop_recorder(pipe)
    real_cell = load_b1_real_cell(plan, question_ids, seed, context)
    filler_lengths = load_filler_lengths(plan, question_ids, seed, context)
    run_info = collect_run_info(context.model, switches, pipe)

    log_path = condition_log_path(plan, seed, context.log_root)
    results = []
    for qid in question_ids:
        if plan.needs_filler_lengths:
            pipe.filler_lengths = filler_lengths[qid]
        row = run_question(evaluator, pipe, recorder, plan, context, qid, seed, donor_sources, real_cell)
        row.update(params=params, seed=seed, model=plan.model, **run_info)
        append_log(log_path, row)
        results.append(result_summary(row))
    return results


def apply_plan_overrides(pipe, plan: ConditionPlan, model) -> None:
    """Set the novelty-wave settings (lakv/novelty_arms.py) on the scored pipeline's config: the sender's cap, task and
    system suffix, the band patch, and the chain depth. A plan with none of them leaves the pipeline untouched."""
    from lakv.novelty_arms import band_layers, chain_prompts
    config = pipe.config
    for name, value in plan.pipe_overrides:
        if name == "band_name":
            config.band_layers = tuple(band_layers(model.config.num_hidden_layers, value))
        else:
            if not hasattr(config, name):
                raise ValueError(f"{type(config).__name__} has no setting {name!r}")
            setattr(config, name, value)
    if plan.depth != 2:
        config.n_agents = plan.depth + 1
        config.system_prompts = chain_prompts(config.system_prompts, plan.depth)


def result_summary(row: dict) -> dict:
    """The part of a log row that the callers save: the score, each agent's hit_limit flag, and the article id
    when the dataset has one (QuALITY: needed for the cluster bootstrap)."""
    summary = {key: row[key] for key in ("score",) + LIMIT_KEYS}
    if row.get("article_id") is not None:
        summary["article_id"] = row["article_id"]
    return summary


def hit_token_limit(gen_ids: Sequence[int], max_new_tokens: int, stop_ids) -> bool:
    """True when a turn used its whole budget without ending on a stop token."""
    return len(gen_ids) >= max_new_tokens and gen_ids[-1] not in stop_ids


def limit_flags(hops: Sequence[dict], max_new_tokens: int, stop_ids) -> Dict[str, Optional[bool]]:
    """hit_limit_agent0/1/2. None for an agent that did not run (a question that could not be scored)."""
    flags: Dict[str, Optional[bool]] = {}
    for agent, key in enumerate(LIMIT_KEYS):
        flags[key] = None
        if agent < len(hops):
            flags[key] = hit_token_limit(hops[agent]["gen_ids"], max_new_tokens, stop_ids)
    return flags


def score_final_answer(plan: ConditionPlan, answer: str, gold: str, aliases: Optional[Sequence[str]] = None):
    """(predicted, correct, f1, think_unclosed). In thinking mode only the text after </think> is scored; an answer with
    no </think> was never reached, so it is wrong (harness/thinking.py). aliases: other accepted answers (MuSiQue)."""
    text = text_to_score(answer, plan.thinking)
    if text is None:
        return None, False, 0.0, True
    predicted, correct, f1 = score_sample(plan.dataset, text, gold, aliases=aliases)
    return predicted, correct, f1, False


def count_unclosed_thinking_as_limit_hit(row: dict, n_agents: int) -> None:
    """A final answer with no </think> counts as the final agent hitting its limit, so the matrix summary can leave it
    out of the 'limit hits excluded' accuracy."""
    if row.get("think_unclosed") and n_agents > 0:
        row[LIMIT_KEYS[n_agents - 1]] = True


def stop_token_ids(pipe) -> set:
    """Every token id that ends a turn. The text pipeline works this out with its own method."""
    if hasattr(pipe, "_stop_ids"):
        return pipe._stop_ids()
    return pipe._eos_ids


def run_question(evaluator: Evaluator, pipe, recorder: Optional[HopIds], plan: ConditionPlan, context: RunContext,
                 qid: int, seed: int, donor_sources: dict, real_cell: dict) -> dict:
    """Run one question and return its log row."""
    sample = context.data[qid]
    question = sample["question"]
    row = {"qid": qid, "config": plan.config_name, "question_key": question_key(question), "question": question,
           "gold": str(sample["answer"]).strip(), "score": None, "predicted": None, "f1": None, "skip_reason": None,
           "article_id": sample.get("article_id"), "article_split": sample.get("split")}
    if sample.get("answer_aliases"):
        row["gold_aliases"] = [str(a).strip() for a in sample["answer_aliases"]]
    if recorder is not None:
        recorder.hops = []
    # Both are refilled by pipe.run(); cleared here in case this question stops before it starts.
    pipe.last_run_hop_records = []
    pipe.last_run_audit_logs = []
    pipe._audit_rng = random.Random(stable_seed("condition", seed, row["question_key"]))
    clear_rebuilds(donor_sources)

    outputs = None
    started = time.perf_counter()
    try:
        if plan.b1 and plan.needs_donor_pool:
            pipe.b1_donor = evaluator._b1_donor_for(real_cell, plan.config_name, question, qid, donor_sources,
                                                    DonorRecordStore())
            row["b1_donor"] = pipe.b1_donor
        result = run_pipeline(pipe, plan, sample, seed, row)
        outputs = list(result.hop_texts) + [result.answer]
        predicted, correct, f1, unclosed = score_final_answer(plan, result.answer, row["gold"], row.get("gold_aliases"))
        row.update(score=int(correct), predicted=predicted, f1=f1, think_unclosed=unclosed)
        row["hop_latencies_s"] = hop_latencies(result)
    except DonorUnavailable as error:
        row["skip_reason"] = f"no donor: {error.reason}"
        row["skip_log"] = error.log
    except RuntimeError as error:   # torch.OutOfMemoryError is a RuntimeError
        if not is_out_of_memory(error):
            raise
        torch.cuda.empty_cache()
        row["skip_reason"] = "out of memory"
    row["wall_time_s"] = time.perf_counter() - started

    hops = recorder.hops if recorder is not None else pipe.last_run_hop_records
    row.update(limit_flags(hops, plan.max_new_tokens, stop_token_ids(pipe)))
    count_unclosed_thinking_as_limit_hit(row, len(hops))
    row["agents"] = agent_entries(context.tokenizer, hops, outputs)
    row.update(pipeline_logs(pipe))
    row["donor_rebuilds"] = recorded_rebuilds(donor_sources)
    return row


def run_pipeline(pipe, plan: ConditionPlan, sample: dict, seed: int, row: dict):
    """pipe.run(), with the reduced passage view for the receivers when the config hides gold passages."""
    _core, hide_spec = split_hide_suffix(plan.config_name, AUDIT_MODE_SUFFIXES)
    if hide_spec is None:
        return pipe.run(sample["question"])
    view, row["hide"] = make_receiver_question(sample["question"], sample["gold_titles"], hide_spec, seed)
    return pipe.run(sample["question"], receiver_question=view)


def is_out_of_memory(error: RuntimeError) -> bool:
    return isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower()


# ── donors ──────────────────────────────────────────────────────────────────


def build_donor_sources(evaluator: Evaluator, plan: ConditionPlan, question_ids: Sequence[int], seed: int,
                        context: RunContext) -> dict:
    """Build or reuse the wrong arm's donor pool. Its questions never depend on question_ids."""
    if not plan.needs_donor_pool:
        return {}
    donor_ids = range(context.donor_start, context.donor_start + context.donor_count)
    overlap = sorted(set(question_ids) & set(donor_ids))
    if overlap:
        raise ValueError(f"questions {overlap[:5]} are donor questions, so they cannot be scored with a wrong arm")
    pool_dir = donor_pool_dir(plan, context.pool_root, context.pool_kind)
    return evaluator._build_donor_sources(
        [plan.config_name], [], context.data, context.donor_start, None, "legacy", plan.dataset, True, seed,
        context.log_root, str(pool_dir), context.donor_count, pool_hop2_only=True,
        hide_seed=seed)


def donor_pool_kind() -> str:
    """on_demand (the default) or stored, from the LAKV_DONOR_POOL environment variable."""
    kind = os.environ.get("LAKV_DONOR_POOL", "on_demand")
    if kind not in DONOR_POOL_KINDS:
        raise ValueError(f"LAKV_DONOR_POOL must be one of {DONOR_POOL_KINDS}, got {kind!r}")
    return kind


def donor_pool_dir(plan: ConditionPlan, pool_root: Path, pool_kind: str) -> Path:
    """The folder that holds the plan's pool. The two kinds never share a folder."""
    return Path(pool_root) / short_model_name(plan.model) / f"{plan.dataset}_{settings_tag(plan)}_{pool_kind}"


def delete_donor_pools(params: Dict[str, object], pool_root: Optional[Path] = None) -> int:
    """Delete the donor pools, of either kind, for this condition's model, dataset and settings. Returns bytes freed.

    Only finished pool folders inside the plan's own folder are deleted (lakv/pool_cleanup.py checks each one)."""
    plan = make_plan(params)
    freed = 0
    for kind in DONOR_POOL_KINDS:
        folder = donor_pool_dir(plan, pool_root or POOL_ROOT, kind)
        for index_file in sorted(folder.glob("*/length_matched/index.json")):
            freed += delete_pool_directory(index_file.parent)
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
    return freed


def donor_pools(donor_sources: dict) -> List[object]:
    return [source.pool for source in donor_sources.values()]


def clear_rebuilds(donor_sources: dict) -> None:
    for pool in donor_pools(donor_sources):
        pool.rebuilds = []


def recorded_rebuilds(donor_sources: dict) -> List[dict]:
    """The donor caches rebuilt for the last question, and whether each matched its checksum (none if stored)."""
    rebuilds = []
    for pool in donor_pools(donor_sources):
        rebuilds.extend(pool.rebuilds)
    return rebuilds


def load_b1_real_cell(plan: ConditionPlan, question_ids: Sequence[int], seed: int, context: RunContext) -> dict:
    """B1 wrong arms: the stream lengths that the real cache arm logged for the same questions and settings.

    Raises if a question has no real-arm row. Skipping it would hide that the arms ran in the wrong order or with
    different settings. A question the real arm could not score has no lengths, so the wrong arm skips it too."""
    if not (plan.b1 and plan.needs_donor_pool):
        return {}
    cache_config, _is_text = split_text_stream(plan.config_name)
    real_config = cache_config[: -len("_audit_length_matched")]
    real_plan = ConditionPlan(plan.model, plan.dataset, real_config, plan.d4_wording, plan.max_new_tokens, True,
                              thinking=plan.thinking)
    path = condition_log_path(real_plan, seed, context.log_root)
    logged = {row["qid"]: row for row in read_log(path)}
    missing = [qid for qid in question_ids if qid not in logged]
    if missing:
        raise RuntimeError(f"run the real cache arm first, with the same settings: {path} has no row for "
                           f"questions {missing[:5]}")
    per_sample = []
    for qid in question_ids:
        lengths = logged[qid].get("b1_relay") if logged[qid]["skip_reason"] is None else None
        per_sample.append({"idx": qid, "b1_relay": lengths})
    return {real_config: {"per_sample": per_sample}}


def load_filler_lengths(plan: ConditionPlan, question_ids: Sequence[int], seed: int, context: RunContext) -> dict:
    """none_filler arm: {qid: the real arm's cache length per agent}, from the real arm's log of the same settings.

    Raises if the real arm has not run on a question, so the arms can never run in the wrong order unnoticed."""
    if not plan.needs_filler_lengths:
        return {}
    real_config = plan.config_name[: -len(CACHE_ARM_SUFFIX["none_filler"])]
    path = condition_log_path(replace(plan, config_name=real_config), seed, context.log_root)
    logged = {row["qid"]: row for row in read_log(path)}
    lengths = {}
    for qid in question_ids:
        if qid not in logged or not logged[qid].get("relay_cache_lens"):
            raise RuntimeError(f"run the real cache arm first, with the same settings: {path} has no cache lengths "
                               f"for question {qid}")
        lengths[qid] = logged[qid]["relay_cache_lens"]
    return lengths


# ── logging ─────────────────────────────────────────────────────────────────


def install_hop_recorder(pipe) -> Optional[HopIds]:
    """Record each hop's exact input on a chain pipeline. The text pipeline already records its own."""
    if hasattr(pipe, "last_run_hop_records"):
        return None
    recorder = HopRecorder(pipe)
    recorder.install()
    return recorder


def agent_entries(tokenizer, hops: Sequence[dict], outputs: Optional[Sequence[str]]) -> List[dict]:
    """Each agent's exact input (token ids and text) and output. A skipped question has no final outputs,
    so its outputs are decoded from the generated ids."""
    entries = []
    for index, hop in enumerate(hops):
        if outputs is not None:
            output = outputs[index]
        else:
            output = tokenizer.decode(hop["gen_ids"], skip_special_tokens=True)
        prompt = tokenizer.decode(hop["prompt_ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        entries.append({"agent": index, "prompt": prompt, "prompt_ids": list(hop["prompt_ids"]), "output": output,
                        "relayed_cache_len": hop.get("injected_len", 0),
                        "gen_tokens": len(hop["gen_ids"]) if hop.get("gen_ids") is not None else None})
    return entries


def pipeline_logs(pipe) -> dict:
    """The pipeline's own records of the last question. Fields a pipeline does not have are None."""
    return {
        "audit_logs": list(getattr(pipe, "last_run_audit_logs", [])),
        "d3": list(getattr(pipe, "last_run_d3_log", [])),
        "relay_cache_lens": getattr(pipe, "last_run_relay_lens", None),
        "b1_relay": getattr(pipe, "last_run_b1", None),
    }


def hop_latencies(result) -> List[float]:
    """Seconds per agent. The text pipeline has one list. The chain has one value per hop, but a chain that
    relays text has no hop stats, so only its last agent is timed."""
    if hasattr(result, "hop_latencies"):
        return list(result.hop_latencies)
    return [hop.latency_seconds for hop in result.hop_stats] + [result.finalizer_latency_seconds]


def collect_run_info(model, switches: ProtocolSwitches, pipe) -> dict:
    """What produced the rows: versions, git commit, protocol switches, decoding and model settings."""
    generation = getattr(pipe.config, "generation_kwargs", None)
    if generation is None:
        generation = {"do_sample": pipe.config.do_sample, "repetition_penalty": pipe.config.repetition_penalty}
    return {"protocol": "v2", "switches": switches.as_dict(), "generation": dict(generation),
            "model_info": model_info(model), "determinism": determinism_settings(), **code_versions()}


@functools.lru_cache(maxsize=1)
def code_versions() -> dict:
    """Read once, when the process starts using them: the loaded code does not change after that."""
    return {"git": git_info(), "versions": library_versions()}


def settings_tag(plan: ConditionPlan) -> str:
    tag = f"{plan.d4_wording}_tok{plan.max_new_tokens}"
    if plan.b1:
        tag += "_b1"
    if plan.thinking:
        tag += "_think"
    if plan.n_children != 2:
        tag += f"_k{plan.n_children}"   # K=2 keeps the tag of every finished fan-in log, so those logs stay valid
    return tag


def short_model_name(model: str) -> str:
    """Readable and unique: the model's own name plus a short hash of its full name."""
    digest = hashlib.sha256(model.encode("utf-8")).hexdigest()[:6]
    return f"{model.split('/')[-1]}_{digest}"


def condition_log_path(plan: ConditionPlan, seed: int, log_root: Path) -> Path:
    name = f"{plan.dataset}_{plan.config_name}_{settings_tag(plan)}_seed{seed}.jsonl"
    return Path(log_root) / short_model_name(plan.model) / name


def append_log(path: Path, row: dict) -> None:
    """One line per question, written straight away, so a crash loses at most the question being run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row, logged_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def read_log(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
