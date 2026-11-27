"""Arm-parity probe (docs/ARM_PARITY_RULE.md). Tested in tests/test_arm_parity_harness.py.

Runs the REAL pipeline code (lakv/pipeline.py, the evaluator's arm configs, the cache substitutions)
on a tiny random-weight model with a real tokenizer and real chat template. No model weights are loaded.
The probe's outputs are garbage tokens, but everything the audit asks about is decided by code and
templates, not by weights: which token ids sit in the relayed cache and where, which special tokens
and turn markers appear, how long the cache is, and which token ids the repetition penalty sees.

The model is forced to emit its stop token at a fixed decode step, so every hop ends on a stop token
like a normal run does.
"""

from typing import Callable, Dict, List, Optional, Sequence

import torch

ARM_CONFIGS = {
    "real": "A_nopass",
    "none": "A_nopass_audit_dropped",
    "zeroed": "A_nopass_audit_zeroed",
    "random": "A_nopass_audit_random",
    "padded": "A_nopass_audit_mismatched",
}
# D2: the none_filler arms (need --fix_d2 and the real arm's cache lengths).
FILLER_CONFIGS = {
    "filler_a": "A_nopass_audit_filler_a",
    "filler_b": "A_nopass_audit_filler_b",
}
SPECIAL_TOKEN_NAMES = ["<s>", "</s>", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "[INST]", "[/INST]",
                       "<think>", "</think>"]
STOP_STEP = 6
TINY_BUDGET = 12
GENERATED = -1       # a generated (content) token in a structural stream: never a special token
ZERO_POSITION = -2   # an all-zero cache position (padding) in a structural stream


# ── tiny model ──────────────────────────────────────────────────────────────


def make_tiny_model(vocab_size: int, eos_ids: Sequence[int], seed: int = 0):
    """Random-weight Qwen2-style model, small enough to run 3,000-token prompts on CPU in a second."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    config = Qwen2Config(vocab_size=vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192,
                         rope_theta=1e6, tie_word_embeddings=True, eos_token_id=list(eos_ids),
                         bos_token_id=eos_ids[0], pad_token_id=eos_ids[0])
    model = Qwen2ForCausalLM(config).eval()
    with torch.no_grad():
        model.model.embed_tokens.weight.mul_(30.0)
    model.generation_config.eos_token_id = list(eos_ids)
    model.generation_config.pad_token_id = eos_ids[0]
    return model


def force_stop_at_step(model, stop_id: int, stop_step: int) -> None:
    """Make `stop_id` win at decode step `stop_step` of every generation.

    A forward with more than one input token (prefill or the pipeline's prime step) is decode step 0.
    Each later one-token forward is the next step.
    """
    state = {"step": 0}
    original = model.forward

    def biased(*args, **kwargs):
        out = original(*args, **kwargs)
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        if input_ids.shape[1] > 1:
            state["step"] = 0
        else:
            state["step"] += 1
        if state["step"] == stop_step:
            out.logits[:, -1, stop_id] += 1000.0
        return out

    model.forward = biased


# ── repetition-penalty scope ────────────────────────────────────────────────


class PenaltyScopeRecorder:
    """Records which token ids HF's RepetitionPenaltyLogitsProcessor sees, per generate() call.

    Also counts the pipeline's own first-token selections (`_sample_next_token`) and whether they
    were given any already-generated ids to penalize.
    """

    def __init__(self, model, pipe=None):
        self.model = model
        self.pipe = pipe
        self.generate_calls: List[dict] = []
        self.first_token_calls: List[dict] = []
        self._original_call = None
        self._original_generate = None
        self._original_sample = None

    def install(self):
        from transformers.generation import logits_process

        recorder = self
        self._original_call = logits_process.RepetitionPenaltyLogitsProcessor.__call__

        def patched_call(processor, input_ids, scores):
            recorder.on_processor_call(input_ids)
            return recorder._original_call(processor, input_ids, scores)

        logits_process.RepetitionPenaltyLogitsProcessor.__call__ = patched_call

        self._original_generate = self.model.generate

        def wrapped_generate(*args, **kwargs):
            input_ids = kwargs.get("input_ids")
            if input_ids is None and args:
                input_ids = args[0]
            recorder.generate_calls.append({"input_len": int(input_ids.shape[1]), "processor_calls": 0,
                                            "first_call_ids": None, "penalty": kwargs.get("repetition_penalty")})
            return recorder._original_generate(*args, **kwargs)

        self.model.generate = wrapped_generate

        if self.pipe is not None:
            self._original_sample = self.pipe._sample_next_token

            def wrapped_sample(logits, generated_ids=None):
                recorder.first_token_calls.append({"n_generated_ids_given": len(generated_ids or [])})
                return recorder._original_sample(logits, generated_ids)

            self.pipe._sample_next_token = wrapped_sample

    def uninstall(self):
        from transformers.generation import logits_process

        logits_process.RepetitionPenaltyLogitsProcessor.__call__ = self._original_call
        self.model.generate = self._original_generate
        if self.pipe is not None:
            self.pipe._sample_next_token = self._original_sample

    def reset(self):
        self.generate_calls = []
        self.first_token_calls = []

    def on_processor_call(self, input_ids) -> None:
        if not self.generate_calls:
            return
        current = self.generate_calls[-1]
        current["processor_calls"] += 1
        if current["first_call_ids"] is None:
            current["first_call_ids"] = input_ids[0].tolist()


def penalty_scope_for_hop(generate_call: Optional[dict], prompt_ids: Sequence[int]) -> Dict[str, object]:
    """What the repetition penalty covered when one hop generated.

    covers_receiver_prompt: the ids the processor saw at its first call end with the whole receiver prompt.
    first_token_ids_seen: how many ids were visible to the processor when the first new token was chosen
    by HF (None if the pipeline chose the first token itself, without any processor).
    """
    if generate_call is None or generate_call["first_call_ids"] is None:
        return {"processor_ran": False, "covers_receiver_prompt": False, "unique_ids_seen_at_first_call": 0,
                "ids_seen_at_first_call": 0}
    seen = generate_call["first_call_ids"]
    prompt = list(prompt_ids)
    covers = len(seen) >= len(prompt) and seen[-len(prompt):] == prompt
    return {"processor_ran": True, "covers_receiver_prompt": bool(covers),
            "unique_ids_seen_at_first_call": len(set(seen)), "ids_seen_at_first_call": len(seen)}


# ── token-level description of a receiver's input ───────────────────────────


def special_token_ids(tokenizer) -> Dict[str, int]:
    """Ids of the special / template tokens this tokenizer actually has."""
    found: Dict[str, int] = {}
    unk = tokenizer.unk_token_id
    for name in SPECIAL_TOKEN_NAMES:
        token_id = tokenizer.convert_tokens_to_ids(name)
        if token_id is None or token_id == unk:
            continue
        found[name] = int(token_id)
    return found


def structure_stream(hops: Sequence[dict], upto_hop: int, stop_ids: Sequence[int] = ()) -> List[int]:
    """Like harness.a1_checks.cache_token_stream, but generated tokens are replaced by GENERATED.

    The probe's generated tokens are random, so only the prompts' tokens (and their positions) mean
    anything; this keeps counts of special tokens honest.

    With --fix_d3 a hop record carries `appended_token_ids`, the tokens fed after the sender's turn (probe_arm copies
    them from the pipeline's d3 log). Stop tokens (`stop_ids`) stay as they are, every other appended token is GENERATED.
    """
    stops = set(stop_ids)
    stream: List[int] = []
    for hop in range(upto_hop):
        record = hops[hop]
        stream.extend(record["prompt_ids"])
        stream.extend([GENERATED] * record["n_gen_in_cache"])
        for token_id in record.get("appended_token_ids", []):
            stream.append(token_id if token_id in stops else GENERATED)
    return stream


def stop_ids_of(special_ids: Dict[str, int]) -> List[int]:
    return [special_ids[n] for n in ("</s>", "<|im_end|>", "<|endoftext|>") if n in special_ids]


def padded_stream(donor_stream: Sequence[int], target_len: int) -> List[int]:
    """What the old 'mismatched' (padded) arm's cache stands for: the donor, cut or zero-padded to target_len."""
    donor = list(donor_stream)
    if len(donor) > target_len:
        return donor[:target_len]
    if len(donor) < target_len:
        return donor + [ZERO_POSITION] * (target_len - len(donor))
    return donor


def positions_of(ids: Sequence[int], token_id: int) -> List[int]:
    return [position for position, value in enumerate(ids) if value == token_id]


def unterminated_generated_runs(full_ids: Sequence[int], stop_ids: Sequence[int]) -> int:
    """How many runs of GENERATED tokens are not followed by a stop token.

    Each run is one sender's output as relayed. The pipeline never feeds a turn's last sampled token (its stop
    token) back through the model, so every relayed output ends without one.
    """
    stops = set(stop_ids)
    count = 0
    position = 0
    while position < len(full_ids):
        if full_ids[position] != GENERATED:
            position += 1
            continue
        while position < len(full_ids) and full_ids[position] == GENERATED:
            position += 1
        followed_by_stop = position < len(full_ids) and full_ids[position] in stops
        if not followed_by_stop:
            count += 1
    return count


def resized_hop_counts(per_sample: Sequence[dict]) -> Dict[str, int]:
    """How many audited hops in a saved padded-arm run had their donor cut or padded to the target shape."""
    n_hops = 0
    n_resized = 0
    for sample in per_sample:
        for log in sample.get("audit_logs") or []:
            n_hops += 1
            if log.get("shape_resized"):
                n_resized += 1
    return {"hops": n_hops, "resized": n_resized}


def describe_input(special_ids: Dict[str, int], stream_ids: Optional[Sequence[int]], relayed_len: int,
                   prompt_ids: Sequence[int]) -> Dict[str, object]:
    """Counts and positions of special tokens in [what the relayed cache stands for | receiver prompt].

    stream_ids is None for arms whose cache is synthetic (zeroed, random): they stand for no tokens.
    Positions are in the receiver's full sequence (cache positions first, then its own prompt).
    """
    stream = list(stream_ids) if stream_ids is not None else []
    n_zero_positions = len([i for i in stream if i == ZERO_POSITION])
    full = stream + list(prompt_ids)
    offset = relayed_len if stream_ids is None else 0
    counts = {}
    positions = {}
    for name, token_id in special_ids.items():
        where = [position + offset for position in positions_of(full, token_id)]
        if where:
            counts[name] = len(where)
            positions[name] = where
    stop_names = [n for n in ("</s>", "<|im_end|>", "<|endoftext|>") if n in special_ids]
    stop_ids = [special_ids[n] for n in stop_names]
    return {"relayed_len": relayed_len, "stream_tokens": len(stream) if stream_ids is not None else None,
            "sender_turns_without_stop_token": unterminated_generated_runs(full, stop_ids),
            "receiver_prompt_len": len(prompt_ids), "receiver_prompt_starts_at_position": relayed_len,
            "zero_positions_in_cache": n_zero_positions, "counts": counts, "positions": positions,
            "stop_tokens_in_input": sum(counts.get(n, 0) for n in stop_names)}


def turn_boundary_problems(special_ids: Dict[str, int], full_ids: Sequence[int]) -> Dict[str, int]:
    """Malformed chat structure in a token sequence.

    Qwen-style: every <|im_start|> assistant turn should be closed by <|im_end|>, so starts and ends should
    pair up once the last (open) assistant turn the receiver will generate is excluded.
    Mistral-style: exactly one <s> (at position 0) and a </s> after every assistant answer.
    """
    problems: Dict[str, int] = {}
    if "<|im_start|>" in special_ids and "<|im_end|>" in special_ids:
        starts = len(positions_of(full_ids, special_ids["<|im_start|>"]))
        ends = len(positions_of(full_ids, special_ids["<|im_end|>"]))
        problems["turn_starts"] = starts
        problems["turn_ends"] = ends
        problems["unclosed_turns_before_receiver"] = max(starts - ends - 1, 0)
    if "<s>" in special_ids:
        bos_positions = positions_of(full_ids, special_ids["<s>"])
        problems["bos_total"] = len(bos_positions)
        problems["bos_not_at_start"] = len([p for p in bos_positions if p != 0])
        problems["eos_total"] = len(positions_of(full_ids, special_ids.get("</s>", -1)))
    return problems


# ── the probe ───────────────────────────────────────────────────────────────


def build_probe_pipeline(model, tokenizer, config_name: str, audit_pool=None, record_pool=None,
                         dataset: str = "hotpotqa", as_experiment: bool = False, fix_d3: bool = False,
                         switches=None):
    """The evaluator's own pipeline for `config_name`.

    `switches` (a lakv.protocol.ProtocolSwitches) turns protocol fixes on; without it only `fix_d3` is read.

    as_experiment=False (the probe): tiny token budgets so a CPU run is fast, greedy, penalty 1.05.
    as_experiment=True: the pipeline exactly as the experiments built it (budgets, penalty from the preset),
    for reading settings. A config that needs a donor pool gets an empty one so it can be built.
    """
    from lakv.causal_audit import KVAuditPool
    from lakv.evaluator import Evaluator, parse_audit_config_name
    from lakv.protocol import ProtocolSwitches

    _base, pool_key, mode, _nopass = parse_audit_config_name(config_name)
    if audit_pool is None and as_experiment and mode == "mismatched":
        audit_pool = KVAuditPool()
    pools = {pool_key: audit_pool} if audit_pool is not None else None
    if switches is None:
        switches = ProtocolSwitches(fix_d3=fix_d3)
    pipe, _kind = Evaluator(model, tokenizer, device="cpu", switches=switches)._build_pipeline(
        config_name, None, dataset=dataset, greedy=as_experiment, audit_pools=pools, record_audit_pool=record_pool)
    if not as_experiment:
        pipe.config.generation_kwargs = dict(pipe.config.generation_kwargs, do_sample=False, repetition_penalty=1.05)
        pipe.config.intermediate_max_new_tokens = TINY_BUDGET
        pipe.config.final_max_new_tokens = TINY_BUDGET
    return pipe


def probe_arm(model, tokenizer, special_ids: Dict[str, int], question: str, config_name: str,
              audit_pool=None, record_pool=None, fix_d3: bool = False, switches=None,
              filler_lengths=None) -> Dict[str, object]:
    """Run one question through one arm's pipeline and describe every receiver hop.

    filler_lengths: for a filler arm, the real arm's cache length per hop (see real_cache_lengths)."""
    pipe = build_probe_pipeline(model, tokenizer, config_name, audit_pool, record_pool, fix_d3=fix_d3,
                                switches=switches)
    pipe.filler_lengths = filler_lengths
    scope = PenaltyScopeRecorder(model, pipe)
    scope.install()
    recorder = HopIds(pipe)
    recorder.install()
    try:
        pipe.run(question)
    finally:
        scope.uninstall()
        recorder.uninstall()

    for d3_entry in pipe.last_run_d3_log:
        recorder.hops[d3_entry["agent_idx"]]["appended_token_ids"] = list(d3_entry["appended_token_ids"])

    hops = []
    n_hops = pipe.config.n_agents
    for hop in range(1, n_hops):
        prompt_ids = recorder.hops[hop]["prompt_ids"]
        relayed_len = recorder.hops[hop]["injected_len"]
        real_stream = structure_stream(recorder.hops, hop, stop_ids_of(special_ids))
        stream_ids = stream_for_arm(config_name, real_stream)
        stands_for_tokens = stream_ids is not None
        entry = describe_input(special_ids, stream_ids, relayed_len, prompt_ids)
        entry["hop"] = hop
        entry["stands_for_tokens"] = stands_for_tokens
        entry["penalty_scope"] = penalty_scope_for_hop(
            scope.generate_calls[hop] if hop < len(scope.generate_calls) else None, prompt_ids)
        entry["pipeline_first_token_calls_with_no_ids_to_penalize"] = sum(
            1 for call in scope.first_token_calls if call["n_generated_ids_given"] == 0)
        entry["audit_log"] = _audit_log_for_hop(pipe, hop)
        entry["receiver_prompt_ids"] = list(prompt_ids)
        if stream_ids is not None:
            entry["full_input_problems"] = turn_boundary_problems(special_ids, list(stream_ids) + list(prompt_ids))
        hops.append(entry)
    return {"config": config_name, "hops": hops, "hop_records": recorder.hops,
            "hop0_prompt_ids": recorder.hops[0]["prompt_ids"]}


def stream_for_arm(config_name: str, real_stream: Sequence[int]) -> Optional[List[int]]:
    """Token ids the relayed cache stands for, or None when it stands for no tokens.

    real: the sender chain's own tokens. none (dropped): nothing is relayed, so an empty stream.
    zeroed / random / mismatched: the cache is synthetic or another question's, so the receiver's own
    pipeline run has no token ids for it (None); the audit script derives the padded arm from a donor run.
    """
    if config_name == "A_nopass":
        return list(real_stream)
    if config_name == "A_nopass_audit_dropped":
        return []
    return None


def _audit_log_for_hop(pipe, hop: int) -> Optional[dict]:
    for log in getattr(pipe, "last_run_audit_logs", []) or []:
        if log.get("agent_idx") == hop:
            return dict(log)
    return None


class HopIds:
    """Minimal hop recorder: prompt ids, generated ids, injected cache length per hop (no caches kept)."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.original_intermediate = pipe._generate_intermediate_with_hidden
        self.original_final = pipe._generate
        self.hops: List[dict] = []

    def install(self):
        self.pipe._generate_intermediate_with_hidden = self._intermediate
        self.pipe._generate = self._final

    def uninstall(self):
        self.pipe._generate_intermediate_with_hidden = self.original_intermediate
        self.pipe._generate = self.original_final

    @staticmethod
    def _cache_len(kv) -> int:
        return 0 if kv is None else int(kv[0][0].shape[2])

    def _intermediate(self, input_ids, injected_kv_tuple=None, max_new=None, position_offset=0,
                      receiver_prompt_len=None, hidden_positions=None):
        out_kv, last_hidden, text = self.original_intermediate(
            input_ids, injected_kv_tuple, max_new=max_new, position_offset=position_offset,
            receiver_prompt_len=receiver_prompt_len, hidden_positions=hidden_positions)
        injected_len = self._cache_len(injected_kv_tuple)
        prompt_len = int(input_ids.shape[1])
        self.hops.append({"prompt_ids": input_ids[0].tolist(), "gen_ids": list(self.pipe._last_generated_ids),
                          "n_gen_in_cache": self._cache_len(out_kv) - injected_len - prompt_len,
                          "injected_len": injected_len})
        return out_kv, last_hidden, text

    def _final(self, input_ids, injected_kv_tuple=None, max_new_tokens=None, position_offset=0,
               receiver_prompt_len=None, capture_confidence=False, hidden_positions=None):
        out = self.original_final(input_ids, injected_kv_tuple, max_new_tokens=max_new_tokens,
                                  position_offset=position_offset, receiver_prompt_len=receiver_prompt_len,
                                  capture_confidence=capture_confidence, hidden_positions=hidden_positions)
        self.hops.append({"prompt_ids": input_ids[0].tolist(), "gen_ids": [], "n_gen_in_cache": 0,
                          "injected_len": self._cache_len(injected_kv_tuple)})
        return out


class HopCaches(HopIds):
    """HopIds that also keeps the cache each hop was handed (`injected`, by hop) and each intermediate hop returned
    (`returned`, by hop). Used by the protocol-switch tests to compare relayed caches with a plain forward pass."""

    def __init__(self, pipe):
        super().__init__(pipe)
        self.injected: Dict[int, object] = {}
        self.returned: Dict[int, object] = {}

    def _intermediate(self, input_ids, injected_kv_tuple=None, **kwargs):
        hop = len(self.hops)
        self.injected[hop] = injected_kv_tuple
        result = super()._intermediate(input_ids, injected_kv_tuple, **kwargs)
        self.returned[hop] = result[0]
        return result

    def _final(self, input_ids, injected_kv_tuple=None, **kwargs):
        self.injected[len(self.hops)] = injected_kv_tuple
        return super()._final(input_ids, injected_kv_tuple, **kwargs)


def teacher_forced_cache(pipe, ids: Sequence[int]) -> tuple:
    """The cache of one plain forward pass over `ids`, as the pipeline's own (key, value) tuples."""
    with torch.no_grad():
        out = pipe.model(input_ids=torch.tensor([list(ids)]), use_cache=True)
    return pipe._to_tuple(out.past_key_values)


def cache_difference(cache_a: tuple, cache_b: tuple) -> float:
    """Largest absolute difference between two caches of the same shape."""
    worst = 0.0
    for (key_a, value_a), (key_b, value_b) in zip(cache_a, cache_b):
        worst = max(worst, float((key_a.float() - key_b.float()).abs().max()),
                    float((value_a.float() - value_b.float()).abs().max()))
    return worst


def comparison_across_arms(probes: Dict[str, dict], key_path: Callable[[dict], object]) -> Dict[str, object]:
    """Apply `key_path` to every arm's probe and report whether all arms agree."""
    values = {arm: key_path(probe) for arm, probe in probes.items()}
    distinct = {repr(v) for v in values.values()}
    return {"values": values, "all_equal": len(distinct) == 1}


def real_cache_lengths(real_probe: dict) -> list:
    """The cache length each hop of a probed real arm was handed (None for hop 0), for the filler arms."""
    records = real_probe["hop_records"]
    return [None] + [record["injected_len"] for record in records[1:]]


def probe_chain_arms(model, tokenizer, special_ids: Dict[str, int], questions: Sequence[str],
                     donor_questions: Sequence[str], fix_d3: bool = False, switches=None) -> Dict[str, List[dict]]:
    """Probe real, none, zeroed, random, padded and a wrong-cache stand-in for each question.

    Donors are real-arm runs of `donor_questions` (held out, like the experiments' donor pools). The padded
    arm uses the evaluator's own 'mismatched' pipeline and pool; its token stream is that donor's stream
    cut or zero-padded to the target length. The wrong arm (length-matched) is a stand-in: the donor's stream
    unmodified (the real arm picks a donor within 5% of the target length and also injects it unmodified).
    """
    from lakv.causal_audit import KVAuditPool

    pool = KVAuditPool(max_size_per_agent=max(20, len(donor_questions) + 1))
    donor_runs = []
    for donor in donor_questions:
        donor_runs.append((donor, probe_arm(model, tokenizer, special_ids, donor, ARM_CONFIGS["real"],
                                            record_pool=pool, fix_d3=fix_d3, switches=switches)))
    arms = ["real", "none", "wrong", "zeroed", "random", "padded"]
    use_fillers = switches is not None and switches.fix_d2
    if use_fillers:
        arms += list(FILLER_CONFIGS)
    results: Dict[str, List[dict]] = {arm: [] for arm in arms}
    for position, question in enumerate(questions):
        for arm in ("real", "none", "zeroed", "random"):
            results[arm].append(probe_arm(model, tokenizer, special_ids, question, ARM_CONFIGS[arm], fix_d3=fix_d3,
                                          switches=switches))
        if use_fillers:
            lengths = real_cache_lengths(results["real"][-1])
            for kind, config in FILLER_CONFIGS.items():
                results[kind].append(probe_arm(model, tokenizer, special_ids, question, config, switches=switches,
                                               filler_lengths=lengths))
        padded = probe_arm(model, tokenizer, special_ids, question, ARM_CONFIGS["padded"], audit_pool=pool,
                           fix_d3=fix_d3, switches=switches)
        derive_padded_streams(padded, donor_runs, special_ids)
        results["padded"].append(padded)
        results["wrong"].append(wrong_stand_in(donor_runs[position % len(donor_runs)][1],
                                               results["real"][-1], special_ids))
    return results


def derive_padded_streams(padded_probe: dict, donor_runs: Sequence, special_ids: Dict[str, int]) -> None:
    """Fill each receiver hop's token description from the donor the audit log names."""
    donors = {question: run for question, run in donor_runs}
    for entry in padded_probe["hops"]:
        log = entry["audit_log"] or {}
        donor_run = donors.get(log.get("donor_question"))
        if donor_run is None:
            continue
        donor_stream = structure_stream(donor_run["hop_records"], entry["hop"], stop_ids_of(special_ids))
        stream = padded_stream(donor_stream, entry["relayed_len"])
        description = describe_input(special_ids, stream, entry["relayed_len"], entry["receiver_prompt_ids"])
        for key in ("stream_tokens", "zero_positions_in_cache", "counts", "positions", "stop_tokens_in_input"):
            entry[key] = description[key]
        entry["stands_for_tokens"] = True
        entry["full_input_problems"] = turn_boundary_problems(special_ids, stream + list(entry["receiver_prompt_ids"]))
        entry["audit_log"] = {k: v for k, v in log.items() if k != "donor_question"}


def wrong_stand_in(donor_run: dict, receiver_run: dict, special_ids: Dict[str, int]) -> dict:
    """The wrong-cache arm: the donor's real stream (unmodified) in front of THIS question's receiver prompt.

    receiver_run is the real-arm probe of the question being answered. It supplies the receiver prompts, the
    decode path and the penalty scope, which are identical for every arm that carries a cache.
    """
    hops = []
    for entry in receiver_run["hops"]:
        stream = structure_stream(donor_run["hop_records"], entry["hop"], stop_ids_of(special_ids))
        description = describe_input(special_ids, stream, len(stream), entry["receiver_prompt_ids"])
        description["hop"] = entry["hop"]
        description["stands_for_tokens"] = True
        description["receiver_prompt_ids"] = entry["receiver_prompt_ids"]
        description["penalty_scope"] = entry["penalty_scope"]
        description["pipeline_first_token_calls_with_no_ids_to_penalize"] = (
            entry["pipeline_first_token_calls_with_no_ids_to_penalize"])
        description["audit_log"] = None
        description["full_input_problems"] = turn_boundary_problems(
            special_ids, stream + list(entry["receiver_prompt_ids"]))
        hops.append(description)
    return {"config": "A_nopass_audit_length_matched (stand-in: donor's real stream)", "hops": hops,
            "hop_records": donor_run["hop_records"], "hop0_prompt_ids": receiver_run["hop0_prompt_ids"]}


# ── what each receiver prompt claims, and what each arm actually provides ───

PROMPT_CLAIMS = [
    {"agent": "Verifier", "phrase": "prior agent's draft answer and reasoning in your context", "needs": "readable_cache"},
    {"agent": "Verifier", "phrase": "context passages given", "needs": "readable_cache"},
    {"agent": "Finalizer", "phrase": "full reasoning and verification in your context", "needs": "readable_cache"},
    {"agent": "Finalizer", "phrase": "copied from the context", "needs": "readable_cache"},
]
AGENT_OF_HOP = {1: "Verifier", 2: "Finalizer"}


def provides_readable_cache(hop_entry: dict) -> bool:
    """True when the receiver's cache stands for real tokens (real, wrong, padded), False for none/zeroed/random."""
    return bool(hop_entry["relayed_len"] > 0 and hop_entry["stands_for_tokens"])


def false_claims_for_hop(hop_entry: dict, system_prompts: Sequence[str]) -> List[str]:
    """Sentences in this hop's receiver system prompt that are false because the arm gives no readable cache."""
    if provides_readable_cache(hop_entry):
        return []
    agent = AGENT_OF_HOP[hop_entry["hop"]]
    prompt = system_prompts[hop_entry["hop"]]
    return [claim["phrase"] for claim in PROMPT_CLAIMS if claim["agent"] == agent and claim["phrase"] in prompt]
