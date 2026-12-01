"""
LAKV research-extensions prototype: RLM-style recursive decomposition
combined with LAKV's KV-relay mechanism, applied to HotpotQA's distractor
passages.

Motivation (see docs/naacl2027_paper_draft.md for the full related-work
reconciliation): Recursive Language Models (Zhang, Kraska, Khattab, arXiv
2512.24601) decompose a long prompt into sub-calls and relay ONLY a
token-limited text answer back to the parent, by design, to bound context
growth -- discarding the sub-call's full computed representation. The
closest adjacent work ("Recursive Models for Long-Horizon Reasoning", arXiv
2603.02112) explicitly considers KV-cache-based return values, but only as
an unimplemented assumption for a theoretical speedup calculation; its real
experiments discard a child call's reasoning entirely, same as RLM. Neither
tests whether relaying the child's KV cache instead of re-tokenized text
changes accuracy or cost -- this module is a minimal testbed for exactly
that question, transplanting this project's existing `A`-vs-`text_agent`
comparison onto a decompose-solve-aggregate topology instead of a fixed
three-role chain.

Proof-of-concept scope (deliberately narrow -- see docs for the staged plan):
  - Fixed, static passage partition into `n_children` groups. NOT RLM's
    dynamic, LM-driven decomposition via a Python REPL -- that is out of
    scope here. This is a real simplification, named as a limitation.
  - Depth-1 recursion only: one aggregator, `n_children` leaf sub-calls,
    no further recursion (matches the reproduction literature's finding
    that RLM recursion beyond depth-1 tends to degrade -- see "Think, But
    Don't Overthink: Reproducing Recursive Language Models", arXiv
    2603.02615).
  - Three return-channel conditions to compare:
      "kv"   -- each child's raw KV cache is relayed directly into the
                aggregator via a fan-in merge (see merge_child_kv), which
                then answers immediately with no intermediate reasoning.
      "text" -- each child's decoded text is concatenated into the
                aggregator's prompt as plain text (RLM's actual mechanism).
      "kv_synthesis" -- same fan-in merge as "kv", but the aggregator first
                generates an explicit reasoning pass over the merged cache
                before answering (see _run_aggregator_reasoning). Added
                after an n=5 spot check (2026-09-10) found plain "kv" losing
                a fact both children clearly reported, plausibly because
                each child's cache was computed in total isolation from the
                other -- unlike "text", where the aggregator's single joint
                forward pass over both children's write-ups lets it
                cross-reference them for free. "kv_synthesis" tries to
                recover that by giving the aggregator its own generation
                step over the merged cache first: those newly generated
                reasoning tokens, unlike the frozen child caches, ARE
                computed attending over both children at once.
  - No compression, no layer selection, no offset-correction/causal-audit
    hooks yet -- deliberately minimal, to validate the multi-source KV
    fan-in position mechanics in isolation before layering anything else
    from lakv/kv_compressor.py or lakv/layer_selector.py on top.
  - Greedy decoding only (do_sample=False); sampling is not implemented.

The RoPE position-shift needed to fan multiple independently-computed child
caches into one combined cache reuses AnchorTable._rope_shift_k
(lakv/anchor_table.py) -- the same constant-position-shift primitive already
validated and in production for config E's offset correction -- applied here
for a new purpose (re-basing an independent child's cache into the
aggregator's combined position range) rather than reimplementing RoPE-shift
math from scratch.
"""

import random as _random_module
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import torch
from transformers import DynamicCache

from lakv.anchor_table import AnchorTable, question_key, require_unscaled_rope
from lakv.cache_corruption import is_corruption_mode, stable_seed
from lakv.causal_audit import apply_causal_audit, KVAuditPool
from lakv.confidence import ConfidenceStats, stats_from_logits


CHILD_SYSTEM_PROMPT = (
    "You are given a subset of the context passages related to a larger "
    "question, along with the full question. Read only the passages given "
    "to you. Do not judge whether these passages are relevant or "
    "sufficient to answer the question -- this is a multi-hop question, "
    "so the answer may depend on connecting a fact in these passages to a "
    "fact in passages you were not given, meaning a passage can matter "
    "even if it does not look directly relevant on its own. Instead, "
    "objectively summarize the key facts in these passages: names, dates, "
    "titles, roles, and relationships, quoting the exact sentence(s) they "
    "come from. Do not attempt to answer the full question yourself -- "
    "only report what these specific passages say."
)

AGGREGATOR_REASONING_SYSTEM_PROMPT = (
    "You have findings from multiple sub-agents, each of whom reviewed a "
    "different subset of the context passages, plus the original question. "
    "This is a multi-hop question -- a fact reported by one sub-agent may "
    "only become useful once connected to a fact reported by a different "
    "sub-agent. Explicitly connect the sub-agents' findings to each other "
    "and to the question, reasoning step by step, before drawing any "
    "conclusion."
)

AGGREGATOR_SYSTEM_PROMPT = (
    "You are the final answer agent. You have findings from multiple "
    "sub-agents, each of whom reviewed a different subset of the context "
    "passages, plus the original question. Combine their findings to "
    "answer the question. Output exactly one line in this format: "
    "The answer is: <answer>. The answer should be a short word or phrase, "
    "not a full sentence. Do not add explanation or any other text."
)


def format_passage(title: str, sentences: List[str]) -> str:
    return f"[{title}] " + " ".join(sentences)


def split_passages(passages: List[str], n_children: int) -> List[List[str]]:
    """Fixed, static, content-agnostic partition -- deliberately not RLM's
    dynamic LM-driven decomposition (see module docstring). Round-robin
    rather than contiguous blocks, so no single child is guaranteed to get
    an all-distractor or all-gold group purely from HotpotQA's own passage
    ordering."""
    groups: List[List[str]] = [[] for _ in range(n_children)]
    for i, p in enumerate(passages):
        groups[i % n_children].append(p)
    return groups


def load_hotpotqa_structured(split: str = "validation", n: Optional[int] = None) -> List[dict]:
    """Like run.py's load_hotpotqa, but keeps passages as a List[str]
    instead of flattening them into one opaque question string -- the
    recursive pipeline needs passage-level granularity to split across
    children. Deliberately a separate loader (not a modification of
    run.py's existing one) to keep this prototype isolated from the
    established pipeline's data path."""
    from datasets import load_dataset
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor")
    data = []
    for item in ds[split]:
        titles = item["context"]["title"]
        sentences = item["context"]["sentences"]
        passages = [format_passage(t, s) for t, s in zip(titles, sentences)]
        data.append({
            "question": item["question"],
            "answer": item["answer"],
            "passages": passages,
        })
    if n is not None:
        data = data[:n]
    return data


@dataclass
class RecursivePipelineConfig:
    n_children: int = 2
    return_channel: str = "kv"       # "kv" | "text" | "kv_synthesis"
    child_max_new_tokens: int = 256
    aggregator_max_new_tokens: int = 128
    aggregator_reasoning_max_new_tokens: int = 200
    child_system_prompt: str = CHILD_SYSTEM_PROMPT
    aggregator_system_prompt: str = AGGREGATOR_SYSTEM_PROMPT
    aggregator_reasoning_system_prompt: str = AGGREGATOR_REASONING_SYSTEM_PROMPT
    generation_kwargs: Dict[str, object] = field(default_factory=lambda: {
        "do_sample": False,
        "repetition_penalty": 1.05,
    })
    # Causal-audit substitution, applied to one or more children's KV
    # before merge_child_kv -- mirrors lakv/causal_audit.py's three-tier
    # test (mode "none"/"zeroed"/"random"/"mismatched") applied to this
    # topology's fan-in merge point instead of the sequential pipeline's
    # hop-to-hop handoff. Only meaningful for return_channel in
    # ("kv", "kv_synthesis") -- ignored for "text" (no KV is merged
    # there).
    #
    # "dropped" (handled entirely in run() below, not in
    # apply_causal_audit, which doesn't know this mode): unlike
    # zeroed/random/mismatched, which replace a child's KV tensor in
    # place, "dropped" removes that child's KV from the merge input list
    # entirely -- a genuinely absent cache, not a substituted one. With
    # causal_audit_child_idx="all" (every child dropped), the aggregator
    # gets no injected KV at all and falls back to a plain,
    # no-past_key_values generation over its own prompt only (see
    # _generate_with_no_kv) -- the fan-in analog of the sequential
    # pipeline's _should_inject_kv gate. Caveat, not yet worked around:
    # AGGREGATOR_SYSTEM_PROMPT still says "You have findings from
    # multiple sub-agents" regardless of causal_audit_mode -- under a
    # full "dropped" run that claim is false, since there is nothing in
    # context. Left unchanged deliberately, so the ablation varies only
    # the cache and not the prompt text -- disclose this in any writeup.
    #
    # causal_audit_child_idx selects WHICH child/children get substituted:
    #   int (default -1, the last child) -- substitutes just that one
    #       child; every OTHER child's real content stays untouched, so
    #       this tests "how much does losing ONE of several sources
    #       hurt" -- a WEAKER, partial-corruption condition, not the same
    #       strength as the sequential pipeline's audit (which replaces
    #       the entire relayed cache). Real-model testing (2026-09-13)
    #       found this understates the effect: with n_children=2, zeroing
    #       only the last child left the other child's real content
    #       available, and exact-match accuracy barely moved (3/10 vs
    #       3/10 real) even though 5/10 individual outputs were still the
    #       expected garbled-gibberish signature -- the aggregate metric
    #       hid a real qualitative effect because roughly half the
    #       question's evidence was still intact.
    #   "all" -- substitutes EVERY child's KV, matching the sequential
    #       pipeline's full-relay-corruption strength exactly (no real
    #       content survives anywhere in the merged cache). This is the
    #       fair, apples-to-apples comparison against Finding 5 -- use
    #       this, not a single int, when the goal is testing whether the
    #       three-tier ordering holds in this topology at all, rather
    #       than a partial-redundancy robustness question.
    causal_audit_mode: str = "none"
    causal_audit_child_idx: Union[int, str] = -1  # int, or "all"
    audit_pool: Optional["KVAuditPool"] = None
    # When given, every child's REAL (pre-substitution) KV is recorded
    # into this pool instead of being used for a substitution -- mirrors
    # LAKVPipeline's record_audit_pool (lakv/pipeline.py) and
    # RLMKVSession's (lakv/rlm_repl_kv.py) exactly, used only by a
    # held-out pre-pass that BUILDS a pool for a later 'mismatched' run
    # to consume via audit_pool above. causal_audit_mode must be "none"
    # whenever this is set -- see __post_init__.
    record_audit_pool: Optional["KVAuditPool"] = None
    # Diagnostic, added 2026-09-18: CanonicalMerge (Section~\ref{sec:related}
    # in the RLM-focused paper draft) identifies a real "directionality
    # flaw" in naive fan-in KV concatenation -- which child's cache gets
    # the privileged, unshifted first position can bias the merged
    # result, independent of which child actually computed what. Our own
    # merge_child_kv always treats child_kvs[0] as unshifted/first; this
    # flag reverses the list ONLY at the merge call site (after audit
    # substitution, so causal_audit_child_idx's target indexing is
    # unaffected -- a substituted child stays "child k" for pool/logging
    # purposes regardless of where it physically lands in the merge). A
    # real accuracy difference between False and True on the identical
    # examples would mean our own merge inherits the same order bias;
    # no difference is itself a positive, checkable result.
    reverse_child_merge_order: bool = False
    # Process-level confidence signature (2026-09-18 research audit --
    # see lakv/confidence.py's module docstring). When True,
    # RecursiveRunResult.confidence is populated with the aggregator's
    # mean top-1 token probability / entropy during its own final-answer
    # generation, generalizing the RLM+KV behavioral signature to this
    # topology's fixed (non-agentic) structure. Off by default.
    capture_confidence: bool = False
    # Passage-access ablation (the converse of LAKVPipeline.
    # receiver_sees_passages): when True, the aggregator's own prompt also
    # contains ALL ten passages, giving it an independent route to the
    # evidence besides the merged child caches. If "the cache is the only
    # route" is what makes the right cache beat none in the fan-in, dropped
    # should catch up to real here. Default False = the original topology.
    aggregator_sees_passages: bool = False
    # Seed for the mismatched-condition donor draw (0 = all earlier runs).
    audit_donor_seed: int = 0
    # Length-matched donors for the fan-in (design: LAKV_runs/fanin_length_matched_design.md;
    # UNTESTED ON GPU). A LengthMatchedSource over a DiskKVAuditPool keyed by CHILD index.
    # Used by causal_audit_mode "length_matched", "shift_control" and "lm_*" corruption modes.
    donor_source: Optional[object] = None

    def __post_init__(self):
        if self.record_audit_pool is not None and self.causal_audit_mode != "none":
            raise ValueError(
                "record_audit_pool is for a held-out pre-pass that BUILDS a pool -- "
                "causal_audit_mode must be 'none' whenever it's set, never a "
                "substitution mode (that would let a 'mismatched' run repopulate "
                "its own pool from the questions it's scoring)."
            )


@dataclass
class RecursiveHopStat:
    child_idx: int
    seq_len: int


@dataclass
class RecursiveRunResult:
    answer: str
    child_texts: List[str]
    hop_stats: List[RecursiveHopStat]
    aggregator_reasoning_text: str = ""
    audit_logs: List[dict] = field(default_factory=list)  # one entry per substituted child, empty if causal_audit_mode == "none"
    confidence: Optional[ConfidenceStats] = None  # only set when RecursivePipelineConfig.capture_confidence


class RecursiveKVPipeline:
    """Minimal depth-1 RLM-style decomposition pipeline, with a KV-relay vs
    text-relay switch on the child->aggregator return channel. Proof-of-
    concept: static partition, no compression, no offset correction, greedy
    decoding only."""

    def __init__(self, model, tokenizer, config: RecursivePipelineConfig,
                 device: str = "cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        # Seeded, reproducible donor selection for "mismatched" mode --
        # matches LAKVPipeline's self._audit_rng exactly (lakv/pipeline.py)
        # and RLMKVSession's (lakv/rlm_repl_kv.py), so this prototype's
        # causal audit is deterministic the same way every other one in
        # this project is, not left to fall back on apply_causal_audit()'s
        # unseeded global-random default.
        import random as _random_module
        self._audit_rng = _random_module.Random(getattr(config, "audit_donor_seed", 0))
        self._agg_prefix = ""  # set per-run when config.aggregator_sees_passages
        self._eos_ids = self._get_stop_token_ids()

    def _get_stop_token_ids(self) -> set:
        ids = set()
        gen_eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        if gen_eos is not None:
            ids.update(gen_eos if isinstance(gen_eos, (list, tuple, set)) else [gen_eos])
        if self.tokenizer.eos_token_id is not None:
            ids.add(self.tokenizer.eos_token_id)
        return ids

    def _build_prompt_ids(self, system_prompt: str, user_content: str) -> torch.Tensor:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return self.tokenizer(
            prompt_text, return_tensors="pt", add_special_tokens=False
        )["input_ids"].to(self.device)

    def _sample_next_token(self, logits: torch.Tensor, generated_ids: Optional[List[int]] = None) -> torch.Tensor:
        kwargs = self.config.generation_kwargs
        repetition_penalty = float(kwargs.get("repetition_penalty", 1.0))
        if repetition_penalty != 1.0 and generated_ids:
            unique_ids = torch.tensor(sorted(set(generated_ids)), device=logits.device, dtype=torch.long)
            seen = logits[0, unique_ids]
            seen = torch.where(seen < 0, seen * repetition_penalty, seen / repetition_penalty)
            logits = logits.clone()
            logits[0, unique_ids] = seen
        if kwargs.get("do_sample", False):
            raise NotImplementedError(
                "Sampling not implemented in this proof-of-concept -- greedy only."
            )
        return logits.argmax(-1, keepdim=True)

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

    @staticmethod
    def _resolve_audit_target_idxs(causal_audit_child_idx: Union[int, str], n_children: int) -> List[int]:
        """Turn RecursivePipelineConfig.causal_audit_child_idx into a
        concrete list of child indices to substitute. Pulled out of run()
        as its own testable unit -- no model/GPU needed to check this
        logic is right, unlike run() itself."""
        if causal_audit_child_idx == "all":
            return list(range(n_children))
        if isinstance(causal_audit_child_idx, int):
            if not (-n_children <= causal_audit_child_idx < n_children):
                raise ValueError(
                    f"causal_audit_child_idx={causal_audit_child_idx} out of "
                    f"range for {n_children} children"
                )
            return [causal_audit_child_idx % n_children]
        raise ValueError(
            f"causal_audit_child_idx must be an int or the string 'all', "
            f"got {causal_audit_child_idx!r}"
        )

    @staticmethod
    def _apply_dropped(child_kvs: List[tuple], target_idxs: List[int]) -> Tuple[List[tuple], List[dict]]:
        """Remove each targeted child's KV from the list entirely (not a
        substituted replacement, like apply_causal_audit's zeroed/random/
        mismatched -- a genuinely absent one) and return (surviving_kvs,
        audit_logs). Logs exactly one {"agent_idx": i, "mode": "dropped"}
        entry per dropped child, regardless of how many survive. Pulled
        out of run() as its own testable unit, same as
        _resolve_audit_target_idxs -- no model/GPU needed to check this
        list-filtering logic is right."""
        audit_logs = [{"agent_idx": i, "mode": "dropped"} for i in target_idxs]
        surviving = [kv for i, kv in enumerate(child_kvs) if i not in target_idxs]
        return surviving, audit_logs

    @staticmethod
    def _should_use_injected_kv(merge_order_kvs: List[tuple]) -> bool:
        """Whether run() should merge+inject a KV cache at all, or fall
        back to _generate_with_no_kv. False only when every child's KV
        was dropped -- mirrors LAKVPipeline._should_inject_kv's role in
        the sequential pipeline's own dropped-KV control, applied here to
        the fan-in merge point instead of a single hop."""
        return bool(merge_order_kvs)

    @staticmethod
    def donor_rng(audit_donor_seed: int, q_key: str, child_idx: int):
        """Per-(question, child) crc32-seeded RNG for the length-matched donor draw."""
        return _random_module.Random(stable_seed("fanin_donor", audit_donor_seed, q_key, child_idx))

    @staticmethod
    def merge_child_kv(child_kvs: List[tuple], rope_theta: float,
                       extra_shifts: Optional[List[int]] = None) -> tuple:
        """Fan-in merge: concatenate N independently-computed child KV
        tuples into one combined cache the aggregator can inject as if it
        were a single upstream sender.

        Child 0's KV is used as-is -- it was computed at local positions
        0..len_0-1, which is also where it needs to sit in the merged
        sequence. Every subsequent child's KV was ALSO computed starting
        from local position 0 (each child ran as an independent forward
        pass with no knowledge of the others), so before concatenating, its
        K tensors need every position shifted by the cumulative length of
        all children already placed before it -- otherwise its RoPE-encoded
        keys would misrepresent their position in the merged sequence (the
        same "position drift" failure mode already characterized in this
        project for config E; here it's corrected for up front instead of
        allowed to happen). V tensors need no shift: RoPE encodes Q/K only.

        Reuses AnchorTable._rope_shift_k -- the same constant-position-shift
        primitive already in production for offset correction -- for a new
        purpose (re-basing an independent child's cache) rather than
        reimplementing RoPE-shift math from scratch. Correctness of the
        underlying algebraic assumption (shifting an already-rotated key by
        delta == rotating the original key directly by position+delta) is
        checked in tests/test_recursive_kv_merge.py, not just asserted here.
        """
        if not child_kvs:
            raise ValueError("merge_child_kv requires at least one child KV tuple")

        n_layers = len(child_kvs[0])
        shifted_per_child: List[tuple] = []
        cumulative_len = 0
        for child_idx, kv in enumerate(child_kvs):
            # extra_shifts (default None = every earlier call, unchanged behavior) adds a
            # per-child RoPE offset on top of the cumulative-length shift. Only the
            # shift_control diagnostic uses it (see run()).
            shift = (cumulative_len if child_idx > 0 else 0) + (extra_shifts[child_idx] if extra_shifts else 0)
            if shift == 0:
                shifted_per_child.append(kv)
            else:
                shifted = tuple(
                    (AnchorTable._rope_shift_k(k, shift=shift, theta=rope_theta), v)
                    for (k, v) in kv
                )
                shifted_per_child.append(shifted)
            cumulative_len += int(kv[0][0].shape[2])

        merged_layers = []
        for layer_idx in range(n_layers):
            ks = [shifted_per_child[c][layer_idx][0] for c in range(len(child_kvs))]
            vs = [shifted_per_child[c][layer_idx][1] for c in range(len(child_kvs))]
            merged_layers.append((torch.cat(ks, dim=2), torch.cat(vs, dim=2)))
        return tuple(merged_layers)

    def _get_rope_theta(self) -> float:
        """The theta used to shift cached keys, which needs unscaled RoPE."""
        require_unscaled_rope(self.model.config)
        if hasattr(self.model.config, 'rope_theta'):
            return self.model.config.rope_theta
        if hasattr(self.model.config, 'rope_parameters'):
            return self.model.config.rope_parameters.get('rope_theta', 1_000_000.0)
        return 1_000_000.0

    def _run_child(self, question: str, passage_group: List[str]) -> Tuple[tuple, str, int]:
        user_content = (
            "Passages:\n" + "\n\n".join(passage_group) + f"\n\nQuestion: {question}"
        )
        input_ids = self._build_prompt_ids(self.config.child_system_prompt, user_content)
        with torch.no_grad():
            gen_out = self.model.generate(
                input_ids=input_ids,
                max_new_tokens=self.config.child_max_new_tokens,
                use_cache=True,
                return_dict_in_generate=True,
                **self.config.generation_kwargs,
            )
        new_tokens = gen_out.sequences[0, input_ids.shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        kv_tuple = self._to_tuple(gen_out.past_key_values)
        seq_len = int(kv_tuple[0][0].shape[2])
        return kv_tuple, text, seq_len

    def _generate_with_injected_kv(
        self, question: str, merged_kv: tuple, capture_confidence: bool = False,
    ) -> Tuple[str, Optional[ConfidenceStats]]:
        user_content = f"{self._agg_prefix}Question: {question}"
        input_ids = self._build_prompt_ids(self.config.aggregator_system_prompt, user_content)
        cache = self._to_dynamic_cache(merged_kv)
        cache_seq_len = int(merged_kv[0][0].shape[2])
        prompt_len = input_ids.shape[1]
        position_ids = torch.arange(
            cache_seq_len, cache_seq_len + prompt_len, device=self.device
        ).unsqueeze(0)
        attention_mask = torch.ones(
            (1, cache_seq_len + prompt_len), dtype=torch.long, device=self.device
        )
        with torch.no_grad():
            out = self.model(
                input_ids=input_ids,
                past_key_values=cache,
                position_ids=position_ids,
                attention_mask=attention_mask,
                use_cache=True,
            )
        running_cache = out.past_key_values
        next_logits = out.logits[:, -1, :]
        cur_pos = cache_seq_len + prompt_len

        first_token = self._sample_next_token(next_logits)
        first_tok_id = first_token.item()
        if first_tok_id in self._eos_ids:
            return "", None
        confidence_logits = [next_logits] if capture_confidence else []
        handoff_mask = torch.ones((1, cur_pos + 1), dtype=torch.long, device=self.device)
        with torch.no_grad():
            gen_out = self.model.generate(
                input_ids=first_token,
                past_key_values=running_cache,
                attention_mask=handoff_mask,
                max_new_tokens=max(self.config.aggregator_max_new_tokens - 1, 1),
                use_cache=True,
                return_dict_in_generate=True,
                output_scores=capture_confidence,
                **self.config.generation_kwargs,
            )
        if capture_confidence:
            confidence_logits.extend(gen_out.scores)
        confidence = stats_from_logits(confidence_logits) if capture_confidence else None
        return self.tokenizer.decode(gen_out.sequences[0].tolist(), skip_special_tokens=True), confidence

    def _run_aggregator_reasoning(self, question: str, merged_kv: tuple) -> Tuple[tuple, str]:
        """Intermediate synthesis step, mirroring this project's existing
        Reasoner->Verifier pattern: generate real reasoning tokens while
        attending over the merged children cache, BEFORE answering.

        Why this helps (see module docstring): the children's caches were
        each computed in isolation and never attended to each other, so
        concatenating them (even position-corrected) doesn't let them
        cross-reference -- only the aggregator's OWN new tokens, generated
        after the merge, get to attend over both at once. Explicitly
        generating a reasoning pass here (instead of jumping straight to a
        one-line answer) gives the model tokens whose K/V genuinely reflect
        both children's content jointly, extending the cache the final
        answer step reads from -- an attempt to recover, via real generated
        tokens, some of what a fresh joint text read gets for free.
        """
        user_content = f"{self._agg_prefix}Question: {question}"
        input_ids = self._build_prompt_ids(self.config.aggregator_reasoning_system_prompt, user_content)
        cache = self._to_dynamic_cache(merged_kv)
        cache_seq_len = int(merged_kv[0][0].shape[2])
        prompt_len = input_ids.shape[1]
        position_ids = torch.arange(
            cache_seq_len, cache_seq_len + prompt_len, device=self.device
        ).unsqueeze(0)
        attention_mask = torch.ones(
            (1, cache_seq_len + prompt_len), dtype=torch.long, device=self.device
        )
        with torch.no_grad():
            out = self.model(
                input_ids=input_ids,
                past_key_values=cache,
                position_ids=position_ids,
                attention_mask=attention_mask,
                use_cache=True,
            )
        running_cache = out.past_key_values
        next_logits = out.logits[:, -1, :]
        cur_pos = cache_seq_len + prompt_len

        first_token = self._sample_next_token(next_logits)
        first_tok_id = first_token.item()
        if first_tok_id in self._eos_ids:
            return self._to_tuple(running_cache), ""
        handoff_mask = torch.ones((1, cur_pos + 1), dtype=torch.long, device=self.device)
        with torch.no_grad():
            gen_out = self.model.generate(
                input_ids=first_token,
                past_key_values=running_cache,
                attention_mask=handoff_mask,
                max_new_tokens=max(self.config.aggregator_reasoning_max_new_tokens - 1, 1),
                use_cache=True,
                return_dict_in_generate=True,
                **self.config.generation_kwargs,
            )
        text = self.tokenizer.decode(gen_out.sequences[0].tolist(), skip_special_tokens=True)
        return self._to_tuple(gen_out.past_key_values), text

    def _generate_from_text(
        self, question: str, child_texts: List[str], capture_confidence: bool = False,
    ) -> Tuple[str, Optional[ConfidenceStats]]:
        findings = "\n\n".join(f"Sub-agent {i}: {t}" for i, t in enumerate(child_texts))
        user_content = f"{findings}\n\nQuestion: {question}"
        input_ids = self._build_prompt_ids(self.config.aggregator_system_prompt, user_content)
        with torch.no_grad():
            gen_out = self.model.generate(
                input_ids=input_ids,
                max_new_tokens=self.config.aggregator_max_new_tokens,
                use_cache=True,
                return_dict_in_generate=True,
                output_scores=capture_confidence,
                **self.config.generation_kwargs,
            )
        new_tokens = gen_out.sequences[0, input_ids.shape[1]:]
        confidence = stats_from_logits(list(gen_out.scores)) if capture_confidence else None
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True), confidence

    def _generate_with_no_kv(
        self, question: str, capture_confidence: bool = False,
    ) -> Tuple[str, Optional[ConfidenceStats]]:
        """The fan-in analog of the sequential pipeline's dropped-KV
        control: the aggregator's own prompt only, no injected cache at
        all -- not a zeroed/random substitute, genuinely absent.

        Prompt construction is identical to _generate_with_injected_kv's
        (same aggregator_system_prompt, same "Question: {question}" user
        content, same _build_prompt_ids call) -- the only thing missing
        here is the cache. Structurally this is _generate_from_text with
        the findings block removed, since a one-shot model.generate()
        call (no manual first-token split) is already the right pattern
        whenever there's no externally-primed cache to set position_ids/
        attention_mask for.
        """
        user_content = f"{self._agg_prefix}Question: {question}"
        input_ids = self._build_prompt_ids(self.config.aggregator_system_prompt, user_content)
        with torch.no_grad():
            gen_out = self.model.generate(
                input_ids=input_ids,
                max_new_tokens=self.config.aggregator_max_new_tokens,
                use_cache=True,
                return_dict_in_generate=True,
                output_scores=capture_confidence,
                **self.config.generation_kwargs,
            )
        new_tokens = gen_out.sequences[0, input_ids.shape[1]:]
        confidence = stats_from_logits(list(gen_out.scores)) if capture_confidence else None
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True), confidence

    def run(self, question: str, passages: List[str]) -> RecursiveRunResult:
        self._agg_prefix = (
            "Passages:\n" + "\n\n".join(passages) + "\n\n"
            if self.config.aggregator_sees_passages else ""
        )
        groups = split_passages(passages, self.config.n_children)
        child_kvs: List[tuple] = []
        child_texts: List[str] = []
        hop_stats: List[RecursiveHopStat] = []

        for i, group in enumerate(groups):
            if not group:
                continue
            kv, text, seq_len = self._run_child(question, group)
            child_kvs.append(kv)
            child_texts.append(text)
            hop_stats.append(RecursiveHopStat(child_idx=i, seq_len=seq_len))
            if self.config.record_audit_pool is not None:
                # Held-out pre-pass only (causal_audit_mode is forced
                # "none" whenever record_audit_pool is set -- see
                # RecursivePipelineConfig.__post_init__). Keyed by this
                # child's own index (i), matching apply_causal_audit's
                # own agent_idx=target_idx usage below, so a later
                # 'mismatched' run substituting child index k draws only
                # from held-out sessions' child-k KVs, not a different
                # child's.
                self.config.record_audit_pool.add(
                    i, question_key(question), kv, question_text=question)

        audit_logs: List[dict] = []
        gap_deltas: Dict[int, int] = {}
        if self.config.causal_audit_mode != "none" and self.config.return_channel in ("kv", "kv_synthesis"):
            target_idxs = self._resolve_audit_target_idxs(
                self.config.causal_audit_child_idx, len(child_kvs)
            )
            child_kvs = list(child_kvs)
            if self.config.causal_audit_mode == "dropped":
                # Unlike zeroed/random/mismatched, which substitute a
                # replacement tensor into the same slot, "dropped" removes
                # the child's KV from the merge input entirely -- there is
                # no substituted content to hand to apply_causal_audit.
                child_kvs, dropped_logs = self._apply_dropped(child_kvs, target_idxs)
                audit_logs.extend(dropped_logs)
            else:
                mode = self.config.causal_audit_mode
                new_mode = mode in ("length_matched", "shift_control") or is_corruption_mode(mode)
                q_key = question_key(question)
                for target_idx in target_idxs:
                    # New modes draw their donor from a per-(question, child) crc32-seeded RNG, so a
                    # skipped/resumed question never shifts another question's draw. Older modes keep
                    # the shared seeded stream (bit-identical to earlier runs).
                    rng = (self.donor_rng(self.config.audit_donor_seed, q_key, target_idx)
                           if new_mode else self._audit_rng)
                    if mode == "shift_control":
                        _donor_kv, dlog = self.config.donor_source.fetch(
                            agent_idx=target_idx, question_key=q_key,
                            real_kv=child_kvs[target_idx], rng=rng)
                        delta = int(dlog["donor_cache_len"]) - int(child_kvs[target_idx][0][0].shape[2])
                        gap_deltas[target_idx] = delta
                        audit_logs.append({"agent_idx": target_idx, "mode": "shift_control",
                                           "delta_positions": delta, **dlog})
                        continue  # real content stays; only the RoPE geometry changes
                    substituted_kv, audit_log = apply_causal_audit(
                        mode, child_kvs[target_idx],
                        agent_idx=target_idx, question_key=q_key,
                        pool=self.config.audit_pool, rng=rng,
                        donor_source=self.config.donor_source,
                        audit_seed=self.config.audit_donor_seed,
                    )
                    child_kvs[target_idx] = substituted_kv
                    audit_logs.append({"agent_idx": target_idx, **audit_log} if new_mode else audit_log)

        merge_order_kvs = list(reversed(child_kvs)) if self.config.reverse_child_merge_order else child_kvs

        cc = self.config.capture_confidence
        reasoning_text = ""
        if self.config.return_channel == "kv":
            if self._should_use_injected_kv(merge_order_kvs):
                extra_shifts = None
                if gap_deltas:
                    # shift_control: real children, but with the RELATIVE geometry a length-matched donor
                    # of length L_d would have produced. The aggregator sits at the real merged length;
                    # a donor run would put it at sum(L_j + d_j), so each child's keys are moved by
                    # (sum of earlier deltas) - (sum of all deltas): same query-key distances, real content.
                    n_c = len(child_kvs)
                    order = list(reversed(range(n_c))) if self.config.reverse_child_merge_order else list(range(n_c))
                    ds = [gap_deltas.get(i, 0) for i in order]
                    total = sum(ds)
                    extra_shifts = [sum(ds[:c]) - total for c in range(n_c)]
                merged_kv = self.merge_child_kv(merge_order_kvs, rope_theta=self._get_rope_theta(),
                                                extra_shifts=extra_shifts)
                answer, confidence = self._generate_with_injected_kv(question, merged_kv, capture_confidence=cc)
            else:
                answer, confidence = self._generate_with_no_kv(question, capture_confidence=cc)
        elif self.config.return_channel == "kv_synthesis":
            merged_kv = self.merge_child_kv(merge_order_kvs, rope_theta=self._get_rope_theta())
            extended_kv, reasoning_text = self._run_aggregator_reasoning(question, merged_kv)
            answer, confidence = self._generate_with_injected_kv(question, extended_kv, capture_confidence=cc)
        elif self.config.return_channel == "text":
            answer, confidence = self._generate_from_text(question, child_texts, capture_confidence=cc)
        else:
            raise ValueError(f"Unknown return_channel: {self.config.return_channel!r}")

        return RecursiveRunResult(
            answer=answer, child_texts=child_texts, hop_stats=hop_stats,
            aggregator_reasoning_text=reasoning_text, audit_logs=audit_logs,
            confidence=confidence,
        )
