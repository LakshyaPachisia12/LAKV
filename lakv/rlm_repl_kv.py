"""
Stage 2: adds a KV-relay alternative to the sub-call boundary in
lakv/rlm_repl.py's Stage 1 REPL mechanism. Kept as a separate module, not
a modification of rlm_repl.py, so Stage 1's now-validated behavior (see
docs/PROGRESS_REPORT.md: real-model exact-match went 0/10 -> 0/10 -> 2/10
-> 3/10 -> 4/10 across five rounds of fixes) stays untouched and
re-runnable as a clean baseline.

The architectural change this requires, and why it's unavoidable: Stage
1's root loop (RLMSession) re-tokenizes the ENTIRE conversation from
scratch on every turn (make_model_generate_fn calls apply_chat_template
over the full message history each time) -- there is no persistent cache
for the root to splice anything into. Testing "relay the sub-call's KV
instead of its decoded text" requires the root itself to carry a real,
continuously-extended KV cache across turns instead of restarting from
text each time -- the same continuation pattern this project's main
pipeline (lakv/pipeline.py) and the recursive fan-in prototype
(lakv/recursive_pipeline.py) already use successfully, applied here to a
turn-by-turn REPL loop instead of a fixed number of agent hops.

Two return-channel conditions:
  "text" -- matches Stage 1 in spirit: a sub-call's answer is decoded to
            text and fed back as new tokens, but now via real KV
            continuation for the root's own turns (instead of full
            re-tokenization), so comparing this against "kv" below
            isolates the return-channel variable specifically, not also
            a difference in the root's own generation mechanism.
  "kv"   -- a sub-call's own computed KV cache (its prompt + its
            generated answer) is RoPE-position-shifted (reusing
            AnchorTable._rope_shift_k, the same primitive validated in
            tests/test_recursive_kv_merge.py) and spliced directly onto
            the root's running cache -- the sub-call's answer is never
            re-tokenized as text for the root to read. The sandboxed
            CODE still receives the sub-call's answer as a normal Python
            string (so control flow like `if "x" in result:` keeps
            working, matching Stage 1), but what the ROOT MODEL attends
            to on its next generation is the real relayed representation,
            not a re-encoded copy of the same text its own code can see.
            A minimal chat-template turn marker (no actual content) is
            still needed to prime the root's next turn -- see
            _turn_marker_ids.

All of Stage 1's validated nudges (grounding, exact-repeat detection,
low-exploration confirmation) are ported onto this new KV-continuing
loop using the same wording, not reimplemented from scratch. The yes/no
and stop-when-found instructions live in RLM_SYSTEM_PROMPT itself
(shared, imported from rlm_repl.py), so both stages get them identically.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import random as _random_module

import torch
from transformers import DynamicCache

from lakv.anchor_table import AnchorTable, question_key, require_unscaled_rope
from lakv.context_ablation import (answer_to_context_scores, select_positions, splice_counts,
                                   splice_selected_child_kv)
from lakv.cache_corruption import stable_seed
from lakv.causal_audit import apply_causal_audit, KVAuditPool
from lakv.confidence import ConfidenceStats, stats_from_logits
from lakv.rlm_repl import (
    CodeSandbox, RLM_SYSTEM_PROMPT, CODE_FENCE_RE, BARE_CALL_RE,
    _references_passages_variable,
)


CHILD_SYSTEM_PROMPT = (
    "Read the given text and respond to the request in it concisely. "
    "You have no memory of any other conversation."
)


# D5 (docs/PROTOCOL_V2.md): the cue variants. "legacy" is the sentence written out in RLMKVSession.run (kept there so the
# arm-parity source check still finds it); "none" appends nothing; "neutral" drops the legacy cue's first sentence, which
# claims something was added to the context (false in the none, zeroed and random arms), and keeps its conditional.
CUE_VARIANTS = (None, "legacy", "none", "neutral")
# D10: what llm_query returns to the root's code in a kv channel under fix_d10. The child's answer reaches the root only
# through the spliced cache (or not at all in the dropped, zeroed and random arms), never as text the code can pass on.
KV_CHANNEL_PLACEHOLDER = "[the sub-call's answer was added to your context]"
NEUTRAL_DECISION_CUE = ("If you now have enough information to answer the question, call final_answer(...) "
                        "instead of checking more passages.")

# Protocol v2, D4 for delegation: the root's system prompt gets one more sentence that is true in every arm. The v1 prompt
# says anything you print() is shown back to you and to "reason about what comes back", which is not what happens in the kv
# channels (the turn's stdout is dropped, and in the none, zeroed and random arms nothing useful comes back). The added
# sentence says so as a possibility. "b1" is the chain's v2_neutral_b wording; "b1_explicit" also says the answer may not be
# about the question. With no wording the prompt is exactly the v1 prompt.
RLM_NEUTRAL_NOTES = {
    "neutral": ("After a sub-call, its answer may or may not reach you: it may be printed back to you, it may be added "
                "to your context, or it may not appear at all."),
    "b1_explicit": ("After a sub-call, its answer may or may not reach you: it may be printed back to you, it may be added "
                    "to your context, or it may not appear at all. Whatever reaches you from a sub-call may or may not "
                    "be about the question above."),
}
RLM_NEUTRAL_NOTES["b1"] = RLM_NEUTRAL_NOTES["neutral"]
PROMPT_WORDINGS = (None, "neutral", "b1", "b1_explicit")

# Delegation v2 (docs/rlm_v2_plan.md): the root sees only the question and the REPL; the sub-agent reads the gold passages.
RLM_V2_SYSTEM_PROMPT = (
    "You are answering a question using a Python REPL. One variable is defined: `question` (str). The documents that "
    "contain the answer are NOT visible to you.\n\n"
    "You have two tools, callable from Python code:\n"
    "  llm_query(request: str) -> str -- asks a fresh sub-assistant that has read the documents to respond to `request`. "
    "It has no memory of this conversation, so put everything it needs to know into `request`, for example:\n"
    "```python\n"
    "llm_query(question)\n"
    "```\n"
    "  final_answer(text: str) -- submits your final answer and ends the session.\n\n"
    "EVERY action -- including a single final_answer(...) call -- MUST be written inside a fenced code block like:\n"
    "```python\n"
    "# your code here\n"
    "```\n"
    "Only the FIRST such block in your response is executed. What the sub-assistant answered may or may not be shown "
    "back to you. Keep your final answer short -- a word or phrase, not a full sentence. If the question is phrased as "
    "yes/no (starts with \"Are\", \"Were\", \"Is\", \"Was\", \"Did\", etc.), your final answer must be exactly "
    "\"yes\" or \"no\".\n\n"
    "Example of the expected format, using an unrelated question (do not reuse its content). In turn 1 you write:\n"
    "```python\n"
    "llm_query(\"In which city is the Example Bridge?\")\n"
    "```\n"
    "and in a later turn, once you know the answer:\n"
    "```python\n"
    "final_answer(\"Example City\")\n"
    "```\n"
    "Each turn contains ONLY code -- never a guess at what the sub-assistant will say."
)
# Appended once if the root has called llm_query zero times after its third turn (or tried to finish without calling it).
LLM_QUERY_NUDGE = "You must call llm_query at least once before final_answer."
LLM_QUERY_NUDGE_TURN = 3


def root_system_prompt(wording: Optional[str] = None, delegation_v2: bool = False) -> str:
    """The root's system prompt: the v1/v2-protocol one, or the delegation v2 one (plus its neutral sentence, if any)."""
    if not delegation_v2:
        return rlm_system_prompt(wording)
    if wording not in PROMPT_WORDINGS:
        raise ValueError(f"prompt_wording must be one of {PROMPT_WORDINGS}, got {wording!r}")
    if wording is None:
        return RLM_V2_SYSTEM_PROMPT
    return RLM_V2_SYSTEM_PROMPT + "\n\n" + RLM_NEUTRAL_NOTES[wording]


# Protocol v2 (2026-12-01, docs/PROTOCOL_V2.md section 8): the sentences of the v1 root prompt that say output comes back are
# replaced for every wording, so no sentence of the prompt is false in an arm. Each pair is (v1 text, wording text). The v1
# prompt itself (rlm_repl.RLM_SYSTEM_PROMPT) is not changed: wording None still gives it byte for byte.
NEUTRAL_REWRITES = (
    ("Anything you print() -- or the value of "
     "the last line, even without print() -- will be shown back to you "
     "(truncated if long). You may take multiple turns: inspect passages, "
     "call llm_query with the actual text of the ones that look relevant, "
     "reason about what comes back, and call final_answer(...) once you "
     "know the answer.",
     "Anything you print() -- or the value of the last line, even without print() -- may or may not be shown back to you. "
     "You may take multiple turns: inspect passages, call llm_query with the actual text of the ones that look relevant, "
     "use whatever of their answers reaches you, and call final_answer(...) once you know the answer."),
    ("The system runs your "
     "code and reports back what happened AS A SEPARATE MESSAGE, AFTER "
     "you write it -- never write your own guess at what that report will "
     "say. Only write the code; wait for the real result:",
     "The system runs your code. A report of what happened may or may not follow as a separate message, after you write "
     "it -- never write your own guess at what a report will say. Only write the code:"),
    ("The system then reports back to you (you do not write this part "
     "yourself):",
     "In this example the system reported back (you do not write this part yourself):"),
)


def neutral_root_prompt() -> str:
    """The v1 root prompt with its three 'output comes back' sentences replaced. Raises if the v1 text has changed."""
    prompt = RLM_SYSTEM_PROMPT
    for old, new in NEUTRAL_REWRITES:
        if old not in prompt:
            raise ValueError(f"the v1 root prompt no longer contains {old[:40]!r}: update NEUTRAL_REWRITES")
        prompt = prompt.replace(old, new)
    return prompt


def rlm_system_prompt(wording: Optional[str] = None) -> str:
    """The root's system prompt. None = the v1 prompt; a d4_wording gives the rewritten prompt plus its neutral sentence."""
    if wording not in PROMPT_WORDINGS:
        raise ValueError(f"prompt_wording must be one of {PROMPT_WORDINGS}, got {wording!r}")
    if wording is None:
        return RLM_SYSTEM_PROMPT
    return neutral_root_prompt() + "\n\n" + RLM_NEUTRAL_NOTES[wording]


@dataclass
class RLMKVRunResult:
    answer: Optional[str]
    hit_max_turns: bool = False
    llm_query_calls: int = 0
    turn_texts: List[str] = field(default_factory=list)  # decoded root responses
    child_texts: List[str] = field(default_factory=list)  # decoded sub-call answers, for inspection
    audit_logs: List[dict] = field(default_factory=list)  # one entry per spliced child KV, "none" if not auditing
    confidence: Optional[ConfidenceStats] = None  # confidence of the turn that produced the final answer; only set when capture_confidence=True and the session finished (None on hit_max_turns)
    # Protocol v2 (record_trace=True) only: everything the root and the sub-calls were given and generated, in order.
    # Kinds: root_prompt, appended_text, turn_marker, splice, root_generated, child_call. Empty otherwise.
    trace: List[dict] = field(default_factory=list)
    nudged_llm_query: bool = False   # delegation v2: the root was told once to call llm_query


class RLMKVSession:
    """Like RLMSession (rlm_repl.py), but the root carries a real,
    continuously-extended KV cache across turns instead of re-tokenizing
    the full conversation each time, and the sub-call boundary can relay
    real KV instead of decoded text (return_channel="kv" vs "text")."""

    def __init__(self, model, tokenizer, device: str = "cuda",
                 return_channel: str = "kv", max_turns: int = 10,
                 child_max_new_tokens: int = 200, root_max_new_tokens: int = 300,
                 causal_audit_mode: str = "none",
                 audit_pool: Optional["KVAuditPool"] = None,
                 audit_generator: Optional[torch.Generator] = None,
                 kv_decision_cue: bool = True,
                 record_audit_pool: Optional["KVAuditPool"] = None,
                 donor_source=None,
                 audit_donor_seed: int = 0,
                 capture_confidence: bool = False,
                 cue_variant: Optional[str] = None,
                 fix_d10: bool = False,
                 fix_d11: bool = False,
                 prompt_wording: Optional[str] = None,
                 record_trace: bool = False,
                 delegation_v2: bool = False,
                 splice_prefix: bool = False,
                 text_bare: bool = False,
                 splice_context: bool = False,
                 splice_sinks_only: bool = False,
                 splice_top_ctx: bool = False):
        """splice_prefix (X4, kv channel, real only): splice each sub-call's WHOLE cache (its prompt, the gold passages
        it read and its answer) instead of the answer region, so the answer's keys and values sit after the context they
        were computed in. text_bare (X4, text channel): after a turn that called llm_query, append only the sub-calls'
        answer texts and then the bare turn marker the kv splice uses, with no "[stdout]" label. Together with the
        existing arms they separate the cache arm's loss into value error (answer K/V detached from its context) and
        framing (label vs bare). docs/plans/THESIS_DECISION_DEC7.md X4.

        fix_d10 (D10): in the kv channel llm_query returns KV_CHANNEL_PLACEHOLDER instead of the child's decoded text
        (child_texts still keeps the text, for inspection). No effect on the text channel.

        fix_d11 (D11): the random arm's noise is seeded per (audit_donor_seed, question), so a rerun gives the same noise.
        prompt_wording (D4): None = the v1 root prompt; a d4_wording adds a neutral sentence (rlm_system_prompt).
        record_trace: keep every token the root and the sub-calls are given and generate (RLMKVRunResult.trace), with a
        hit_limit flag on each generated turn. Off = nothing is kept and nothing changes.

        delegation_v2: the v2 layout of docs/rlm_v2_plan.md. The root sees only the question (its `passages` list is empty) and
        a v2 prompt; run(..., gold_passages=...) gives the sub-agent those passages; no confirmation turn; no grounding
        nudge; a root that has not called llm_query after its third turn, or that tries to finish without calling it, gets
        LLM_QUERY_NUDGE once. False = the old layout, unchanged.

        cue_variant (D5): None = the old behaviour, set by kv_decision_cue (True: the legacy cue, False: no cue).
        "legacy" forces the legacy cue, "none" forces no cue, "neutral" appends NEUTRAL_DECISION_CUE after every kv
        splice, in every arm. Only the kv channel ever gets a cue.

        causal_audit_mode: "none" (real child KV spliced, default) /
        "zeroed" / "random" / "mismatched" / "dropped" -- substitutes the
        child's KV BEFORE it is spliced onto the root's cache, mirroring
        lakv/causal_audit.py's three-tier test applied to this session's
        one splice point (there is no per-hop agent_idx here the way the
        sequential pipeline has one per agent; every child call in a
        session is treated as the same audit point, agent_idx=0). Only
        meaningful when return_channel="kv" -- ignored for "text" (no KV
        is ever spliced there, so there is nothing to substitute).
        "mismatched" requires a pre-built audit_pool (see KVAuditPool) of
        held-out sessions' real child KVs; "zeroed"/"random" need none.

        "dropped" is handled entirely in run(), not in
        apply_causal_audit (which doesn't know this mode): unlike
        zeroed/random/mismatched, which substitute a replacement tensor
        before splice_child_kv runs, "dropped" skips splice_child_kv
        entirely -- the child call genuinely happened (its own text is
        still returned to the sandboxed code, same as every other mode),
        but the root's cache is never extended with that child's KV at
        all, only the plain turn marker, exactly as if no sub-call KV
        existed to relay. Caveat, not worked around: the kv_decision_cue
        text below ("A sub-call's answer was just added to your context
        above") still fires identically under dropped, where that's
        false -- left unchanged deliberately, so this ablation varies
        only the cache and not the decision-cue mechanic; disclose this
        in any writeup, the same false-premise caveat already disclosed
        for the sequential and fan-in topologies' own prompts.

        kv_decision_cue: experimental addition (2026-09-16), only takes
        effect when return_channel="kv". Adds a content-free "consider
        calling final_answer now" nudge after every splice -- see the
        comment at its call site for the real-model observation that
        motivated it. Default True; pass False to reproduce this file's
        exact pre-2026-09-16 behavior for comparison.

        record_audit_pool: when given, every child call's REAL (pre-
        substitution) KV is recorded into this pool instead of being used
        for a substitution -- mirrors LAKVPipeline's record_audit_pool
        (lakv/pipeline.py) exactly, used only by a held-out pre-pass that
        BUILDS a pool for a later 'mismatched' run to consume via
        audit_pool above. causal_audit_mode should be "none" whenever
        this is set -- never pass both record_audit_pool and a non-"none"
        causal_audit_mode on the same session, for the same reason
        LAKVPipeline forbids combining audit_pool and record_audit_pool:
        a 'mismatched' run would silently repopulate its own pool from
        the questions it's scoring.

        capture_confidence: process-level confidence signature (2026-09-18
        research audit -- see lakv/confidence.py's module docstring).
        When True, RLMKVRunResult.confidence is populated with the mean
        top-1 probability / entropy of the ROOT TURN that actually
        produced the final answer (the turn whose code called
        final_answer(...)), generalizing this session's existing
        behavioral signature (turn count, timeout rate, delegation
        calls -- see docs/PROGRESS_REPORT.md 2026-09-17) with a signal
        the other two topologies in this project can also produce."""
        if return_channel not in ("text", "kv"):
            raise ValueError(f"Unknown return_channel: {return_channel!r}")
        if causal_audit_mode not in ("none", "zeroed", "random", "mismatched", "dropped", "length_matched"):
            raise ValueError(f"Unknown causal_audit_mode: {causal_audit_mode!r}")
        if record_audit_pool is not None and causal_audit_mode != "none":
            raise ValueError(
                "record_audit_pool is for a held-out pre-pass that BUILDS a pool -- "
                "causal_audit_mode must be 'none' whenever it's set, never a "
                "substitution mode (that would let a 'mismatched' run repopulate "
                "its own pool from the questions it's scoring)."
            )
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.return_channel = return_channel
        self.max_turns = max_turns
        self.child_max_new_tokens = child_max_new_tokens
        self.root_max_new_tokens = root_max_new_tokens
        self.causal_audit_mode = causal_audit_mode
        self.audit_pool = audit_pool
        self.audit_generator = audit_generator
        self.kv_decision_cue = kv_decision_cue
        if cue_variant not in CUE_VARIANTS:
            raise ValueError(f"cue_variant must be one of {CUE_VARIANTS}, got {cue_variant!r}")
        self.cue_variant = cue_variant
        self.fix_d10 = fix_d10
        self.fix_d11 = fix_d11
        rlm_system_prompt(prompt_wording)   # raises for an unknown wording
        self.prompt_wording = prompt_wording
        self._trace: Optional[List[dict]] = None   # a list during run() when record_trace, else None
        self.record_trace = record_trace
        self.delegation_v2 = delegation_v2
        self.confirm_gate = not delegation_v2   # the confirmation turn is part of the old layout only
        if splice_prefix and (return_channel != "kv" or causal_audit_mode != "none"):
            raise ValueError("splice_prefix is defined for the kv channel's real arm (causal_audit_mode 'none') only")
        if text_bare and return_channel != "text":
            raise ValueError("text_bare is defined for the text channel only")
        # N5a: splice_context splices the child's prompt region [0, prompt_len) only (no answer tokens).
        if splice_context and (return_channel != "kv" or causal_audit_mode != "none" or splice_prefix):
            raise ValueError("splice_context is defined for the kv channel's real arm only, without splice_prefix")
        self.splice_context = splice_context
        # ACL experiment C (lakv/context_ablation.py): the answer region plus the first 8 tokens (sinks), or plus the sinks and
        # the 10% of prompt tokens the answer attends to most. Each is its own arm; none combines with another splice option.
        if (splice_sinks_only or splice_top_ctx) and (return_channel != "kv" or causal_audit_mode != "none"):
            raise ValueError("splice_sinks_only / splice_top_ctx are defined for the kv channel's real arm only")
        if sum(map(bool, (splice_prefix, splice_context, splice_sinks_only, splice_top_ctx))) > 1:
            raise ValueError("splice_prefix, splice_context, splice_sinks_only and splice_top_ctx exclude each other")
        self.splice_sinks_only = splice_sinks_only
        self.splice_top_ctx = splice_top_ctx
        self.splice_prefix = splice_prefix
        self.text_bare = text_bare
        if cue_variant == "legacy":
            self.kv_decision_cue = True
        self.record_audit_pool = record_audit_pool
        # length_matched: AnswerRegionSource over a DiskAnswerRegionPool (UNTESTED ON GPU)
        if causal_audit_mode == "length_matched" and donor_source is None:
            raise ValueError("causal_audit_mode='length_matched' requires a donor_source (AnswerRegionSource)")
        self.donor_source = donor_source
        self.audit_donor_seed = audit_donor_seed
        self.capture_confidence = capture_confidence
        # Seeded, reproducible donor selection for "mismatched" mode --
        # matches LAKVPipeline's self._audit_rng exactly (lakv/pipeline.py),
        # so this prototype's causal audit is deterministic the same way
        # every other one in this project is, not left to fall back on
        # apply_causal_audit()'s unseeded global-random default.
        import random as _random_module
        self._audit_rng = _random_module.Random(0)
        self._eos_ids = self._get_stop_token_ids()

    def _get_stop_token_ids(self) -> set:
        ids = set()
        gen_eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        if gen_eos is not None:
            ids.update(gen_eos if isinstance(gen_eos, (list, tuple, set)) else [gen_eos])
        if self.tokenizer.eos_token_id is not None:
            ids.add(self.tokenizer.eos_token_id)
        return ids

    @staticmethod
    def _to_tuple(pkv) -> tuple:
        if isinstance(pkv, tuple):
            return pkv
        if isinstance(pkv, DynamicCache) and hasattr(pkv, "to_legacy_cache"):
            return pkv.to_legacy_cache()
        layers = []
        for layer in pkv:
            if isinstance(layer, tuple):
                layers.append((layer[0], layer[1]))
            else:
                layers.append((layer.keys, layer.values))
        return tuple(layers)

    @staticmethod
    def _to_dynamic_cache(kv_tuple: tuple) -> DynamicCache:
        cache = DynamicCache()
        for layer_idx, (k, v) in enumerate(kv_tuple):
            cache.update(k, v, layer_idx)
        return cache

    def _get_rope_theta(self) -> float:
        """The theta used to shift cached keys, which needs unscaled RoPE."""
        require_unscaled_rope(self.model.config)
        if hasattr(self.model.config, 'rope_theta'):
            return self.model.config.rope_theta
        if hasattr(self.model.config, 'rope_parameters'):
            return self.model.config.rope_parameters.get('rope_theta', 1_000_000.0)
        return 1_000_000.0

    @staticmethod
    def _cache_len(kv: Optional[tuple]) -> int:
        return int(kv[0][0].shape[2]) if kv is not None else 0

    @staticmethod
    def _should_splice_child_kv(causal_audit_mode: str) -> bool:
        """Whether a completed child call's KV should be spliced onto
        the root's cache at all. False only for "dropped" -- the fan-in/
        sequential-pipeline analog of their own _should_inject_kv /
        _should_use_injected_kv gates, applied here to this session's
        one splice point instead of a per-hop or per-child decision."""
        return causal_audit_mode != "dropped"

    def _extend(self, kv: Optional[tuple], input_ids: torch.Tensor) -> Tuple[tuple, torch.Tensor]:
        """One forward pass appending `input_ids` onto `kv`. Returns the
        extended cache and logits for the final new position, so the
        caller can immediately sample the next token without a second
        forward pass."""
        cache_len = self._cache_len(kv)
        position_ids = torch.arange(
            cache_len, cache_len + input_ids.shape[1], device=self.device
        ).unsqueeze(0)
        attention_mask = torch.ones(
            (1, cache_len + input_ids.shape[1]), dtype=torch.long, device=self.device
        )
        past = self._to_dynamic_cache(kv) if kv is not None else None
        with torch.no_grad():
            out = self.model(
                input_ids=input_ids, past_key_values=past,
                position_ids=position_ids, attention_mask=attention_mask,
                use_cache=True,
            )
        return self._to_tuple(out.past_key_values), out.logits[:, -1, :]

    def _record(self, entry: dict) -> None:
        """Add one entry to the trace of the current run (nothing when the trace is off)."""
        if self._trace is not None:
            self._trace.append(entry)

    def _extend_text(self, kv: Optional[tuple], text: str) -> Tuple[tuple, torch.Tensor]:
        ids = self.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        )["input_ids"].to(self.device)
        self._record({"kind": "appended_text", "text": text, "ids": ids[0].tolist()})
        return self._extend(kv, ids)

    def _turn_marker_ids(self) -> torch.Tensor:
        """Just the chat-template boilerplate that closes the previous
        turn and opens a new assistant turn (e.g. Qwen's
        "<|im_end|>\\n<|im_start|>assistant\\n"), with no actual content
        -- derived from the tokenizer's own template rather than
        hardcoded, so it stays correct if the model/template changes.
        Used to prime the root's next generation after splicing a
        child's KV directly, so the ONLY relayed content is the spliced
        KV itself, not a re-tokenized restatement of it."""
        placeholder = "PLACEHOLDER"
        full = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": placeholder}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        idx = full.index(placeholder)
        marker_text = full[idx + len(placeholder):]
        return self.tokenizer(
            marker_text, return_tensors="pt", add_special_tokens=False
        )["input_ids"].to(self.device)

    def _sample_next_token(self, logits: torch.Tensor, generated_ids: List[int]) -> torch.Tensor:
        """Greedy sampling with a repetition penalty applied against the
        FULL session's generated tokens so far (every turn, not just the
        current one) -- mirrors pipeline.py's _sample_next_token exactly,
        for the same reason it exists there.

        Real-model testing (2026-09-10) found severe repetition loops
        (final_answer("Brooklyn") repeated dozens of times) in BOTH
        return channels, ruling out the KV splice as the cause. Root
        cause: model.generate()'s own repetition_penalty only sees the
        input_ids passed to that specific call -- a handful of new
        tokens per turn in this continuation-based loop, not the several
        turns' worth of history actually sitting in the cache. Stage 1
        never hit this because it re-tokenizes the WHOLE conversation
        every turn, so generate()'s own penalty saw everything each time;
        this session's cache-continuation design loses that for free and
        has to track it manually instead."""
        repetition_penalty = 1.05
        if generated_ids:
            unique_ids = torch.tensor(sorted(set(generated_ids)), device=logits.device, dtype=torch.long)
            seen = logits[0, unique_ids]
            seen = torch.where(seen < 0, seen * repetition_penalty, seen / repetition_penalty)
            logits = logits.clone()
            logits[0, unique_ids] = seen
        return logits.argmax(-1, keepdim=True)  # greedy, matching Stage 1

    def _generate_from_primed(self, kv: tuple, next_logits: torch.Tensor,
                               max_new_tokens: int) -> Tuple[tuple, str, Optional[ConfidenceStats]]:
        """Given an already-primed cache and logits for its next token,
        generate token-by-token (not via model.generate()'s fast path --
        see _sample_next_token's docstring for why that loses session-
        wide repetition tracking in this continuation-based design).

        Stops as soon as a complete action (a closed ```python fence, or
        a recognizable bare final_answer/llm_query call) has been
        produced, rather than running the full max_new_tokens budget.
        Real-model testing (2026-09-10) found that without this, nothing
        stopped the model from free-associating PAST the action it just
        wrote -- inventing a fake "[stdout]" observation and a second
        fake action, all within one uninterrupted generation, before the
        real system ever got to respond. Since this loop's whole design
        extends the cache with whatever gets generated, that invented
        continuation was being baked permanently into the session's real
        notes alongside (and sometimes instead of) the real system
        feedback -- explaining messy output in BOTH return channels
        equally, since the bug lives in this shared root loop, not the
        notes-vs-summary swap being tested."""
        generated: List[int] = []
        confidence_logits: List[torch.Tensor] = []
        running_kv = kv
        logits = next_logits
        cur_pos = self._cache_len(kv)
        used_whole_budget = False
        for step in range(max_new_tokens):
            used_whole_budget = step == max_new_tokens - 1
            next_token = self._sample_next_token(logits, self._session_generated_ids + generated)
            tok_id = next_token.item()
            if tok_id in self._eos_ids:
                used_whole_budget = False
                break
            if self.capture_confidence:
                # Raw (pre-repetition-penalty) logits -- same treatment
                # applied identically to every audit condition, so it
                # doesn't bias the real-vs-audited comparison this exists
                # to serve. See lakv/confidence.py's module docstring.
                confidence_logits.append(logits)
            generated.append(tok_id)
            running_kv, logits = self._extend(running_kv, next_token)
            cur_pos += 1
            partial_text = self.tokenizer.decode(generated, skip_special_tokens=True)
            if CODE_FENCE_RE.search(partial_text) or BARE_CALL_RE.search(partial_text):
                used_whole_budget = False
                break
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        self._record({"kind": "root_generated", "ids": list(generated), "text": text,
                      "max_new_tokens": max_new_tokens, "hit_limit": used_whole_budget})
        self._session_generated_ids.extend(generated)
        confidence = stats_from_logits(confidence_logits) if self.capture_confidence else None
        return running_kv, text, confidence

    def _run_child(self, passages_context: str) -> Tuple[tuple, str, int]:
        """Compute a sub-call's own KV cache (its prompt + its generated
        answer) as an independent forward pass -- mirrors
        recursive_pipeline.py's _run_child. Also returns the prompt
        length, so the caller can splice only the GENERATED ANSWER
        portion (see splice_child_kv's answer_only_from arg) -- the
        child's own system/user framing ("read this and respond
        concisely") is boilerplate specific to its own throwaway role,
        not meaningful content for the root to attend to, and real-model
        testing (2026-09-10) found splicing it in raw produced confused,
        sometimes blank root output (the root's first sampled token after
        the splice was immediately EOS) -- consistent with the root
        attending to a stranger's unlabeled internal scaffolding rather
        than a clean answer."""
        messages = [
            {"role": "system", "content": CHILD_SYSTEM_PROMPT},
            {"role": "user", "content": passages_context},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        input_ids = self.tokenizer(
            prompt_text, return_tensors="pt", add_special_tokens=False
        )["input_ids"].to(self.device)
        with torch.no_grad():
            gen_out = self.model.generate(
                input_ids=input_ids, max_new_tokens=self.child_max_new_tokens,
                use_cache=True, return_dict_in_generate=True,
                do_sample=False, repetition_penalty=1.05,
            )
        kv_tuple = self._to_tuple(gen_out.past_key_values)
        prompt_len = int(input_ids.shape[1])
        new_tokens = gen_out.sequences[0, prompt_len:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        generated = new_tokens.tolist()
        self._last_child_ids = input_ids[0].tolist() + generated      # the sub-call's own sequence (experiment C scoring)
        self._record({"kind": "child_call", "prompt": prompt_text, "prompt_ids": input_ids[0].tolist(),
                      "gen_ids": generated, "output": text, "max_new_tokens": self.child_max_new_tokens,
                      "hit_limit": len(generated) >= self.child_max_new_tokens and generated[-1] not in self._eos_ids})
        return kv_tuple, text, prompt_len

    @staticmethod
    def splice_child_kv(root_kv: tuple, child_kv: tuple, rope_theta: float,
                         answer_only_from: int = 0, pre_sliced_start: Optional[int] = None) -> tuple:
        """Append an independently-computed child KV cache onto the
        root's running cache, RoPE-shifting the child's K tensors to
        start at the root's current length -- the same primitive
        validated in tests/test_recursive_kv_merge.py's merge_child_kv,
        applied here to extend an existing session rather than merging
        fresh siblings into a new aggregator.

        answer_only_from: if > 0, only child_kv[:, :, answer_only_from:, :]
        is spliced (the child's generated answer), dropping its own
        prompt/framing tokens entirely -- see _run_child's docstring for
        why. The dropped prefix still shaped the answer tokens' own K/V
        via attention when the child computed them; it just isn't
        re-included as separate, foreign-framed content in the root's
        own context.

        BUG FIXED 2026-09-16: this used shift=root_len unconditionally,
        which is only correct when answer_only_from == 0 (matching
        merge_child_kv's validated usage in recursive_pipeline.py, which
        always splices a child's KV in full starting at its own position
        0 -- that usage never exercises a non-zero starting offset). Once
        answer_only_from is dropped, the retained answer tokens' own
        RoPE-encoded positions already start at answer_only_from, not 0
        -- shifting by the full root_len re-based them to
        root_len + answer_only_from instead of root_len, a real
        position-drift bug (same class as this project's own documented
        offset-corrector alignment bugs, just newly introduced by this
        file's answer-only truncation, which the original validated
        primitive was never tested against). Root-caused from a real-model
        run (2026-09-16, n=10) where every example that actually crossed
        the child-call boundary showed the "kv" channel degrading into
        word-salad or outright repetition-loop collapse relative to the
        SAME question's "text" channel -- consistent with worse drift on
        longer child prompts (bigger answer_only_from -> bigger error).
        Fix: shift by root_len - answer_only_from, so the retained
        tokens' positions land at exactly root_len, root_len+1, ...,
        matching what a real continuation would look like."""
        root_len = RLMKVSession._cache_len(root_kv)
        if pre_sliced_start is not None:
            # child_kv is ALREADY an answer region whose K carries the RoPE positions
            # pre_sliced_start, pre_sliced_start+1, ... (a length-matched donor's stored answer
            # region). No slicing; identical to passing the full child cache with
            # answer_only_from == pre_sliced_start (checked in tests/test_rlm_length_matched.py).
            merged_layers = []
            for (rk, rv), (ck, cv) in zip(root_kv, child_kv):
                ck_shifted = AnchorTable._rope_shift_k(ck, shift=root_len - pre_sliced_start, theta=rope_theta)
                merged_layers.append((torch.cat([rk, ck_shifted], dim=2), torch.cat([rv, cv], dim=2)))
            return tuple(merged_layers)
        merged_layers = []
        for (rk, rv), (ck, cv) in zip(root_kv, child_kv):
            if answer_only_from > 0:
                ck = ck[:, :, answer_only_from:, :]
                cv = cv[:, :, answer_only_from:, :]
            ck_shifted = AnchorTable._rope_shift_k(ck, shift=root_len - answer_only_from, theta=rope_theta)
            merged_layers.append((
                torch.cat([rk, ck_shifted], dim=2),
                torch.cat([rv, cv], dim=2),
            ))
        return tuple(merged_layers)

    def _splice_length_matched(self, root_kv: tuple, real_child_kv: tuple, prompt_len: int,
                               q_key: str, call_index: int) -> Tuple[tuple, dict]:
        """length_matched audit for one child call: splice a donor's ANSWER REGION of the same
        length (within 5%) as the real child's answer region, positioned by the donor's own
        prompt length. No padding, no truncation, and the root receives the donor's answer
        (the old padded arm gave it the donor's tail). Raises DonorUnavailable when no donor
        qualifies; the caller skips the whole session. The donor draw uses a per-(question,
        call) crc32-seeded RNG, so it does not depend on how many other questions ran."""
        call_rng = _random_module.Random(stable_seed("rlm_donor", self.audit_donor_seed, q_key, call_index))
        donor_region, dlog = self.donor_source.fetch(
            agent_idx=0, question_key=q_key, real_kv=real_child_kv, rng=call_rng, prompt_len=prompt_len)
        spliced = self.splice_child_kv(root_kv, donor_region, self._get_rope_theta(),
                                       pre_sliced_start=dlog["donor_prompt_len"])
        return spliced, {"mode": "length_matched", "call_index": call_index, **dlog}

    def run(self, question: str, passages: List[str], gold_passages: Optional[List[str]] = None) -> RLMKVRunResult:
        """gold_passages: delegation v2 only. The sub-agent reads these before the root's request; `passages` is ignored."""
        if self.delegation_v2 and not gold_passages:
            raise ValueError("delegation_v2 needs gold_passages")
        if gold_passages and not self.delegation_v2:
            raise ValueError("gold_passages are only used by delegation_v2")
        self._session_generated_ids: List[int] = []
        self._trace = [] if self.record_trace else None
        q_key = question_key(question)
        audit_logs: List[dict] = []
        init_messages = [
            {"role": "system", "content": root_system_prompt(self.prompt_wording, self.delegation_v2)},
            {"role": "user", "content": f"Question: {question}"},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            init_messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        input_ids = self.tokenizer(
            prompt_text, return_tensors="pt", add_special_tokens=False
        )["input_ids"].to(self.device)
        self._record({"kind": "root_prompt", "text": prompt_text, "ids": input_ids[0].tolist()})

        kv, next_logits = self._extend(None, input_ids)
        kv, response, last_turn_confidence = self._generate_from_primed(kv, next_logits, self.root_max_new_tokens)

        pending_child_kv: Dict[str, Optional[tuple]] = {"kv": None, "prompt_len": 0, "ids": None}
        child_texts: List[str] = []

        def llm_query_and_capture(text: str) -> str:
            child_input = "\n\n".join(gold_passages) + "\n\n" + text if gold_passages else text
            kv_tuple, decoded_text, prompt_len = self._run_child(child_input)
            if self.return_channel == "kv":
                pending_child_kv["kv"] = kv_tuple
                pending_child_kv["prompt_len"] = prompt_len
                pending_child_kv["ids"] = self._last_child_ids
                if self.record_audit_pool is not None:
                    # Held-out pre-pass only (causal_audit_mode is forced
                    # "none" whenever record_audit_pool is set -- see
                    # __init__): record the REAL, full (prompt+answer)
                    # child KV, matching exactly what apply_causal_audit()
                    # substitutes against below -- pool.sample()'s
                    # target_shape check needs the same pre-truncation
                    # shape a 'mismatched' run will later compare against.
                    if getattr(self.record_audit_pool, "records_answer_regions", False):
                        # length_matched pool: keep only the answer region + the child's prompt length
                        self.record_audit_pool.add(0, q_key, kv_tuple, question_text=question,
                                                   prompt_len=prompt_len)
                    else:
                        self.record_audit_pool.add(0, q_key, kv_tuple, question_text=question)
            child_texts.append(decoded_text)
            if self.fix_d10 and self.return_channel == "kv":
                return KV_CHANNEL_PLACEHOLDER
            return decoded_text

        sandbox = CodeSandbox(question, [] if self.delegation_v2 else passages, llm_query=llm_query_and_capture)
        touched_passages = False
        nudged_about_grounding = False
        nudged_about_repetition = False
        low_exploration_confirmed = False
        nudged_llm_query = False
        last_code: Optional[str] = None
        passage_touch_turns = 0
        llm_query_calls = 0
        turn_texts: List[str] = [response]

        for turn_number in range(self.max_turns):
            match = CODE_FENCE_RE.search(response)
            if match is not None:
                code = match.group(1)
            else:
                bare_match = BARE_CALL_RE.search(response)
                if bare_match is not None:
                    func_name, quote, arg = bare_match.groups()
                    code = f"{func_name}({quote}{arg}{quote})"
                else:
                    kv, next_logits = self._extend_text(
                        kv,
                        "No ```python code block found in your last "
                        "response. Write code in a fenced ```python "
                        "block to continue, or call final_answer(...) "
                        "inside one to finish.",
                    )
                    kv, response, last_turn_confidence = self._generate_from_primed(kv, next_logits, self.root_max_new_tokens)
                    turn_texts.append(response)
                    continue

            if _references_passages_variable(code):
                touched_passages = True
                passage_touch_turns += 1
            code_repeated = (last_code is not None and code.strip() == last_code.strip())
            last_code = code

            pending_child_kv["kv"] = None
            pre_call_count = sandbox.llm_query_calls
            pre_child_texts = len(child_texts)
            turn = sandbox.execute(code)
            if sandbox.llm_query_calls > pre_call_count:
                llm_query_calls += sandbox.llm_query_calls - pre_call_count

            if sandbox.done and self.delegation_v2 and llm_query_calls == 0 and not nudged_llm_query:
                # v2: an answer without any llm_query does not count. Undo it and say so once.
                nudged_llm_query = True
                sandbox.done = False
                sandbox.answer = None
                kv, next_logits = self._extend_text(kv, LLM_QUERY_NUDGE)
                kv, response, last_turn_confidence = self._generate_from_primed(kv, next_logits, self.root_max_new_tokens)
                turn_texts.append(response)
                continue

            if sandbox.done:
                if self.confirm_gate and passage_touch_turns < 3 and not low_exploration_confirmed:
                    low_exploration_confirmed = True
                    tentative_answer = sandbox.answer
                    sandbox.done = False
                    sandbox.answer = None
                    kv, next_logits = self._extend_text(
                        kv,
                        f"Before finalizing: you have only directly "
                        f"looked at {passage_touch_turns} of "
                        f"{len(passages)} passages so far, and your "
                        f"answer was going to be {tentative_answer!r}. "
                        "If you're confident that's correct, call "
                        "final_answer(...) again to confirm. Otherwise, "
                        "check a few more passages first -- the answer "
                        "may still be sitting in one you haven't read.",
                    )
                    kv, response, last_turn_confidence = self._generate_from_primed(kv, next_logits, self.root_max_new_tokens)
                    turn_texts.append(response)
                    continue

                return RLMKVRunResult(
                    answer=sandbox.answer, hit_max_turns=False,
                    llm_query_calls=llm_query_calls, turn_texts=turn_texts,
                    child_texts=child_texts, audit_logs=audit_logs,
                    confidence=last_turn_confidence, trace=self._trace or [], nudged_llm_query=nudged_llm_query,
                )

            if turn.error:
                kv, next_logits = self._extend_text(kv, f"[error]\n{turn.error}")
            elif self.return_channel == "kv" and pending_child_kv["kv"] is not None:
                if self.causal_audit_mode == "length_matched":
                    kv, dlog = self._splice_length_matched(
                        kv, pending_child_kv["kv"], pending_child_kv["prompt_len"], q_key, llm_query_calls)
                    audit_logs.append(dlog)
                elif self._should_splice_child_kv(self.causal_audit_mode):
                    child_kv_to_splice, audit_log = apply_causal_audit(
                        self.causal_audit_mode, pending_child_kv["kv"],
                        agent_idx=0, question_key=q_key,
                        pool=self.audit_pool, generator=self.audit_generator,
                        rng=self._audit_rng, audit_seed=self.audit_donor_seed, seed_random=self.fix_d11,
                    )
                    audit_logs.append(audit_log)
                    child_total = self._cache_len(child_kv_to_splice)      # before any truncation
                    if self.splice_context:
                        # N5a: the child's prompt region only. Its positions already start at 0, so this is the
                        # answer_only_from == 0 shift applied to a truncated child cache.
                        plen = pending_child_kv["prompt_len"]
                        child_kv_to_splice = tuple((k[:, :, :plen, :], v[:, :, :plen, :])
                                                   for k, v in child_kv_to_splice)
                    plen = pending_child_kv["prompt_len"]
                    if self.splice_sinks_only or self.splice_top_ctx:
                        scores = None
                        if self.splice_top_ctx:
                            scores = (answer_to_context_scores(self.model, pending_child_kv["ids"][:child_total], plen,
                                                               self.device)
                                      if child_total > plen else torch.zeros(plen))
                        keep = select_positions(plen, child_total, "top10" if self.splice_top_ctx else "sinks", scores)
                        kv = splice_selected_child_kv(kv, child_kv_to_splice, keep, self._get_rope_theta())
                    else:
                        kv = self.splice_child_kv(
                            kv, child_kv_to_splice, self._get_rope_theta(),
                            answer_only_from=0 if (self.splice_prefix or self.splice_context) else plen,
                        )
                        keep = (list(range(child_total)) if self.splice_prefix
                                else list(range(plen)) if self.splice_context else list(range(plen, child_total)))
                    audit_logs[-1] = dict(audit_logs[-1], splice=splice_counts(plen, child_total, keep))
                else:
                    # "dropped": a real child KV exists but is never
                    # spliced -- root's cache gets only the turn marker,
                    # exactly as if this call had no KV to relay at all.
                    audit_logs.append({"agent_idx": 0, "mode": "dropped"})
                self._record({"kind": "splice", "mode": self.causal_audit_mode,
                              "relayed": self._should_splice_child_kv(self.causal_audit_mode)})
                marker_ids = self._turn_marker_ids()
                self._record({"kind": "turn_marker", "ids": marker_ids[0].tolist()})
                kv, next_logits = self._extend(kv, marker_ids)
                if self.cue_variant == "neutral":
                    kv, next_logits = self._extend_text(kv, NEUTRAL_DECISION_CUE)
                elif self.kv_decision_cue and self.cue_variant != "none":
                    # Real-model testing (2026-09-16) found the "kv" channel
                    # specifically prone to never stopping even after a
                    # sub-call plainly found the answer (one example made 8
                    # calls, the 2nd already correct, and ran out of turns
                    # without ever calling final_answer) -- a plausible
                    # mechanistic reason: "text" channel sees the actual
                    # decoded answer as an explicit "[llm_query result] ..."
                    # cue (see the stdout branch below); "kv" only gets a
                    # bare turn marker after a splice, with nothing textual
                    # signaling that something decisive may have just
                    # arrived. This adds a content-FREE decision cue --
                    # it does not reveal the child's answer (that would
                    # partially reintroduce the text channel's own
                    # mechanism, confounding the very comparison this
                    # channel exists to make) -- only prompts the model to
                    # pause and consider whether it already has enough
                    # information, leaving what "enough" means entirely to
                    # what the spliced KV itself conveys.
                    kv, next_logits = self._extend_text(
                        kv,
                        "A sub-call's answer was just added to your "
                        "context above. If you now have enough information "
                        "to answer the question, call final_answer(...) "
                        "instead of checking more passages.",
                    )
            elif self.text_bare and len(child_texts) > pre_child_texts:
                # X4: the sub-calls' answers as plain tokens, then the bare turn marker, framed like the kv splice
                kv, next_logits = self._extend_text(kv, "\n".join(child_texts[pre_child_texts:]))
                marker_ids = self._turn_marker_ids()
                self._record({"kind": "turn_marker", "ids": marker_ids[0].tolist()})
                kv, next_logits = self._extend(kv, marker_ids)
            else:
                kv, next_logits = self._extend_text(kv, f"[stdout]\n{turn.stdout}")

            if code_repeated and not nudged_about_repetition:
                nudged_about_repetition = True
                kv, next_logits = self._extend_text(
                    kv,
                    "Note: that is the exact same code as your last "
                    "attempt, and it will produce the same result "
                    "again. Try a different approach -- e.g. a "
                    "different search term, or just printing each "
                    "passage directly to see what's actually there, "
                    "instead of re-running the same filter.",
                )
            elif (not touched_passages and not nudged_about_grounding and not self.delegation_v2
                    and sandbox.llm_query_calls >= 2):
                nudged_about_grounding = True
                kv, next_logits = self._extend_text(
                    kv,
                    "Note: you have called llm_query more than once "
                    "without ever reading any of the `passages` list "
                    "(e.g. passages[i]) yourself. llm_query has no "
                    "access to `passages` either, so open-ended "
                    "questions with no passage text attached will keep "
                    "getting you unreliable guesses. Try inspecting the "
                    "actual passages directly before asking further "
                    "questions -- the answer may still be sitting in "
                    "one you haven't read.",
                )

            if (self.delegation_v2 and llm_query_calls == 0 and not nudged_llm_query
                    and turn_number + 1 >= LLM_QUERY_NUDGE_TURN):
                nudged_llm_query = True
                kv, next_logits = self._extend_text(kv, LLM_QUERY_NUDGE)

            kv, response, last_turn_confidence = self._generate_from_primed(kv, next_logits, self.root_max_new_tokens)
            turn_texts.append(response)

        return RLMKVRunResult(
            answer=None, hit_max_turns=True, llm_query_calls=llm_query_calls,
            turn_texts=turn_texts, child_texts=child_texts, audit_logs=audit_logs, trace=self._trace or [],
            nudged_llm_query=nudged_llm_query,
        )
