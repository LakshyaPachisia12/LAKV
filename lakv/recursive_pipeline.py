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
from lakv import mmlu_pro
from lakv.confidence import ConfidenceStats, stats_from_logits
from lakv.kv_compressor import KVCompressor
from lakv.protocol import ProtocolSwitches, relay_tail, relayed_turn_ids, strip_leading_bos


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


# Protocol v2, D4: one aggregator prompt for every arm. Each sentence is true whether the context holds the children's
# findings, wrong findings, or nothing at all (the "none" arm). The v1 prompt says "You have findings from multiple
# sub-agents", which is false when every child is dropped. "b1" is the wording of the chain's v2_neutral_b template.
AGGREGATOR_FORMAT_SENTENCES = (
    "Output exactly one line in this format: The answer is: <answer>. The answer should be a short word or phrase, "
    "not a full sentence. Do not add explanation or any other text."
)
NEUTRAL_AGGREGATOR_PROMPTS = {
    "neutral": (
        "You are the final answer agent for the question below. Your context may or may not include findings from "
        "other agents who each read part of the passages. " + AGGREGATOR_FORMAT_SENTENCES
    ),
    "b1_explicit": (
        "You are the final answer agent for the question below. Your context may or may not include findings from "
        "other agents who each read part of the passages, and any such findings may or may not be about the question "
        "below. " + AGGREGATOR_FORMAT_SENTENCES
    ),
}
NEUTRAL_AGGREGATOR_PROMPTS["b1"] = NEUTRAL_AGGREGATOR_PROMPTS["neutral"]


def neutral_aggregator_prompt(wording: str) -> str:
    """The D4 aggregator system prompt for a d4_wording ("neutral", "b1" or "b1_explicit")."""
    if wording not in NEUTRAL_AGGREGATOR_PROMPTS:
        raise ValueError(f"d4_wording must be one of {sorted(NEUTRAL_AGGREGATOR_PROMPTS)}, got {wording!r}")
    return NEUTRAL_AGGREGATOR_PROMPTS[wording]


# paper 2 (docs/paper2/FRAMEWORK.md): how the children's caches reach the aggregator.
#   concat             the real arm's merge (child 0 at 0.., child 1 shifted after it). Must reproduce the real arm.
#   right_aligned      same slots, but each child's keys are rotated so its LAST token sits right before the
#                      aggregator: every child is equally recent (positions overlap across children, as in
#                      Parallel Context Windows). Tests whether the "last child is read" effect is recency.
#   reencode           concat cache, plus the children's output texts written into the aggregator's message (the
#                      text arm's format). Those tokens are encoded after the cache, so they attend to BOTH children:
#                      a short re-read that a stream of independently built caches never gets.
#   reencode_evidence  as reencode, but each child's cache is cut to its prompt (system, passages, question): the
#                      evidence is relayed as KV, the conclusions as re-encoded text.
#   block_bias         concat, with `bias` added to the attention logits of every child block except the last
#                      (lakv/span_mask.py, all layers): a direct correction of the recency weighting.
#   left_aligned       every child STARTS at the same position s = T - max(L), so the longest child ends right before
#                      the aggregator (the geometry of Parallel-Synthesis, arXiv 2606.14672, and APE's position reuse).
#                      Shorter children end max(L) - L_c tokens earlier than under right_aligned.
#   right_gap          right_aligned, then every child moved `bias` positions further from the aggregator (the merge's
#                      bias field holds the gap in tokens). Both children stay equally recent, but far. Separates
#                      "absolute distance to the query" (accuracy falls with the gap for both children) from "the nearer
#                      block wins the competition" (accuracy stays at right_aligned) (docs/plans/THESIS_DECISION_DEC7.md X3).
MERGE_STRATEGIES = ("concat", "right_aligned", "reencode", "reencode_evidence", "block_bias", "left_aligned",
                    "right_gap")


def right_aligned_extra_shifts(lengths: List[int]) -> List[int]:
    """extra_shifts for merge_child_kv that put child c at positions T-L_c .. T-1 (T = sum of lengths).

    merge_child_kv shifts child c by cumulative_c (0 for child 0) plus extra_c, so extra_c = T - L_c - cumulative_c."""
    total = sum(lengths)
    shifts, cumulative = [], 0
    for length in lengths:
        shifts.append(total - length - cumulative)
        cumulative += length
    return shifts


def left_aligned_extra_shifts(lengths: List[int]) -> List[int]:
    """extra_shifts that put every child at positions s .. s+L_c-1 with s = T - max(L) (a shared start)."""
    start = sum(lengths) - max(lengths)
    shifts, cumulative = [], 0
    for length in lengths:
        shifts.append(start - cumulative)
        cumulative += length
    return shifts


def right_gap_extra_shifts(lengths: List[int], gap: int) -> List[int]:
    """right_aligned, with every child moved `gap` positions earlier: child c at T-L_c-gap .. T-1-gap.

    Positions may go below 0 for a large gap; RoPE scores depend only on the query-key distance, so that is harmless
    for unscaled RoPE (the only kind _get_rope_theta accepts)."""
    if gap < 0:
        raise ValueError(f"gap must be >= 0, got {gap}")
    return [shift - gap for shift in right_aligned_extra_shifts(lengths)]


def merge_extra_shifts(strategy: str, lengths: List[int], bias: float = 0.0) -> Optional[List[int]]:
    """The extra_shifts of one merge strategy (None: plain concatenation)."""
    if strategy == "right_aligned":
        return right_aligned_extra_shifts(lengths)
    if strategy == "left_aligned":
        return left_aligned_extra_shifts(lengths)
    if strategy == "right_gap":
        return right_gap_extra_shifts(lengths, int(bias))
    return None


def slice_kv(kv: tuple, end: int) -> tuple:
    """The first `end` slots of every layer's K and V."""
    return tuple((k[:, :, :end, :], v[:, :, :end, :]) for (k, v) in kv)


def quantize_child_kv(kv: tuple, mode: str) -> Tuple[tuple, int, int]:
    """One child's cache as the aggregator would receive it: quantized with KVCompressor(mode) and restored, on its
    own, before any position shift. Returns (restored cache in the original dtype, original bytes, compressed bytes).

    `mode` may end in ":k_only" or ":v_only" (R-072, an isolation ablation): the whole cache is still quantized, but only
    that half is replaced by its restored values; the other half stays exactly as the child built it. The byte counts are
    then those of the full quantization and do not describe what a sender would transmit.

    `mode` may also be "KMODE|VMODE" (R-078, a mixed scheme): the keys are quantized and restored with KMODE and the
    values with VMODE. The compressed bytes are then exact for what a sender would transmit: KMODE's key payload and key
    scales/zero-points plus VMODE's value payload and value scales/zero-points (see mixed_mode_bytes)."""
    if "|" in mode:
        return _quantize_child_kv_mixed(kv, mode)
    mode, _, only = mode.partition(":")
    if only not in ("", "k_only", "v_only"):
        raise ValueError(f"unknown component {only!r} (have k_only, v_only)")
    compressor = KVCompressor(mode)
    message = compressor.compress(kv)
    restored = compressor.decompress(message, device=kv[0][0].device)
    restored = tuple((k.to(kv[i][0].dtype), v.to(kv[i][1].dtype)) for i, (k, v) in enumerate(restored))
    if only == "k_only":
        restored = tuple((k, kv[i][1]) for i, (k, _) in enumerate(restored))
    elif only == "v_only":
        restored = tuple((kv[i][0], v) for i, (_, v) in enumerate(restored))
    return restored, message.original_bytes, message.compressed_bytes


def half_bytes(message, half: str) -> int:
    """The bytes of one half ("k" or "v") of a KVMessage, counted the way KVCompressor.compress counts the whole: the
    stored (packed) payload plus 4 bytes each for the scale and the zero-point of every group. A 16-bit layer has no
    scales to send."""
    total = 0
    for layer in message.layers:
        q = layer.k_q if half == "k" else layer.v_q
        scale = layer.k_scale if half == "k" else layer.v_scale
        total += q.nbytes
        if layer.bits != 16:
            total += scale.numel() * 4 * 2
    return total


def _quantize_child_kv_mixed(kv: tuple, mode: str) -> Tuple[tuple, int, int]:
    """quantize_child_kv for "KMODE|VMODE": keys restored from KMODE, values from VMODE, exact transmitted bytes."""
    k_mode, _, v_mode = mode.partition("|")
    if not k_mode or not v_mode or ":" in mode or "|" in v_mode:
        raise ValueError(f"mixed mode must be 'KMODE|VMODE' with no ':' suffix, got {mode!r}")
    k_comp, v_comp = KVCompressor(k_mode), KVCompressor(v_mode)
    k_msg, v_msg = k_comp.compress(kv), v_comp.compress(kv)
    device = kv[0][0].device
    k_restored = k_comp.decompress(k_msg, device=device)
    v_restored = v_comp.decompress(v_msg, device=device)
    restored = tuple((k_restored[i][0].to(k.dtype), v_restored[i][1].to(v.dtype)) for i, (k, v) in enumerate(kv))
    return restored, k_msg.original_bytes, half_bytes(k_msg, "k") + half_bytes(v_msg, "v")


def block_bias_spans(lengths: List[int], bias: float, n_layers: int) -> Dict[int, tuple]:
    """relay_span_mask spec: `bias` on the key slots of every child block but the last, in every layer."""
    end = sum(lengths[:-1])
    if end == 0 or bias == 0.0:
        return {}
    return {layer: (0, end, float(bias)) for layer in range(n_layers)}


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


def load_2wiki_structured(split: str = "validation", n: Optional[int] = None) -> List[dict]:
    """2WikiMultihopQA (framolfese repackaging) with passages kept apart. The field layout is the same as HotpotQA's
    (context.title / context.sentences, 10 passages per item), so the passages are formatted by the same format_passage and
    the questions are the same ones, in the same order, as run.py's load_2wikimultihopqa (the chain's loader)."""
    from datasets import load_dataset
    ds = load_dataset("framolfese/2WikiMultihopQA")
    data = []
    for item in ds[split]:
        titles = item["context"]["title"]
        sentences = item["context"]["sentences"]
        data.append({"question": item["question"], "answer": item["answer"],
                     "passages": [format_passage(t, s) for t, s in zip(titles, sentences)]})
    if n is not None:
        data = data[:n]
    return data


def load_structured(dataset: str, split: str = "validation", n: Optional[int] = None) -> List[dict]:
    """The structured loader of a dataset by its harness name (hotpotqa | 2wikimultihopqa | mmlupro).

    MMLU-Pro ignores `split` (always its test split, lakv/mmlu_pro.py); its "passages" are the ten option lines."""
    if dataset == "mmlupro":
        return mmlu_pro.load_structured(n)
    if dataset == "hotpotqa":
        return load_hotpotqa_structured(split, n)
    if dataset == "2wikimultihopqa":
        return load_2wiki_structured(split, n)
    raise ValueError(f"no structured loader for dataset {dataset!r}")


# What the children split. "passages": retrieved passages, round-robin. "options": the ten answer options of a
# multiple-choice question, A-E to child 0 and F-J to child 1 (MMLU-Pro, lakv/mmlu_pro.py).
FANIN_TASKS = ("passages", "options")


@dataclass
class RecursivePipelineConfig:
    n_children: int = 2
    task: str = "passages"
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
    # Protocol v2 switches (docs/PROTOCOL_V2.md, lakv/protocol.py). With every switch off the pipeline behaves exactly
    # as before. See RecursiveKVPipeline._run_child_v2 and _aggregate_v2 for what each switch does here.
    switches: ProtocolSwitches = field(default_factory=ProtocolSwitches)
    # Qwen3 thinking mode (docs/PROTOCOL_V2.md, section 7). Off = the template closes the <think> block empty.
    enable_thinking: bool = False

    def __post_init__(self):
        if self.task not in FANIN_TASKS:
            raise ValueError(f"task must be one of {FANIN_TASKS}, got {self.task!r}")
        if self.task == "options" and not self.switches.fix_d4:
            raise ValueError("task 'options' needs fix_d4: only the neutral aggregator prompt exists for it")
        if self.switches.enabled() and self.return_channel == "kv_synthesis":
            raise ValueError("protocol switches are not implemented for return_channel 'kv_synthesis'")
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
    # Protocol v2 only: one entry per agent in run order (children, then the aggregator): the exact prompt, the generated
    # ids and the output. See RecursiveKVPipeline._agent_record. Empty with every switch off.
    agents: List[dict] = field(default_factory=list)


@dataclass
class Decoded:
    """One decode: the cache afterwards, every generated id (the stop token included), and the logits if asked for."""
    cache: object
    gen_ids: List[int]
    scores: list


@dataclass
class ChildTurn:
    """One child's turn under protocol v2."""
    kv: tuple
    text: str
    prompt_ids: List[int]
    gen_ids: List[int]
    d3: Optional[dict] = None   # what D3 appended to the cache (None when D3 is off)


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
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.config.enable_thinking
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

    def _get_rope_theta(self):
        """What _rope_shift_k needs to shift cached keys: theta for unscaled RoPE, the model's own inverse frequencies
        for llama3 RoPE. Any other scaled type is refused."""
        config = self.model.config
        rope = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
        if rope.get("rope_type", rope.get("type")) == "llama3":
            return self.model.model.rotary_emb.inv_freq.detach().float()
        require_unscaled_rope(self.model.config)
        if hasattr(self.model.config, 'rope_theta'):
            return self.model.config.rope_theta
        if hasattr(self.model.config, 'rope_parameters'):
            return self.model.config.rope_parameters.get('rope_theta', 1_000_000.0)
        return 1_000_000.0

    def _split(self, pieces: List[str]) -> List[List[str]]:
        """Which pieces each child reads."""
        if self.config.task == "options":
            return mmlu_pro.split_options(pieces, self.config.n_children)
        return split_passages(pieces, self.config.n_children)

    def _child_user_content(self, question: str, group: List[str]) -> str:
        if self.config.task == "options":
            return mmlu_pro.child_user_content(question, group)
        return "Passages:\n" + "\n\n".join(group) + f"\n\nQuestion: {question}"

    def _run_child(self, question: str, passage_group: List[str]) -> Tuple[tuple, str, int]:
        user_content = self._child_user_content(question, passage_group)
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

    # ── protocol v2 (docs/PROTOCOL_V2.md) ─────────────────────────────────────

    def _uses_protocol_v2(self) -> bool:
        return bool(self.config.switches.enabled())

    def _decode_primed(self, input_ids: torch.Tensor, kv_tuple: Optional[tuple], max_new_tokens: int,
                       capture_confidence: bool) -> Decoded:
        """D1: one forward pass over the prompt (after `kv_tuple`, or an empty cache), the first token picked with no
        penalty, then generate() on the generated tokens only. The same decode for every arm."""
        if kv_tuple is None:
            cache, cache_len = DynamicCache(), 0
        else:
            cache, cache_len = self._to_dynamic_cache(kv_tuple), int(kv_tuple[0][0].shape[2])
        prompt_len = input_ids.shape[1]
        position_ids = torch.arange(cache_len, cache_len + prompt_len, device=self.device).unsqueeze(0)
        attention_mask = torch.ones((1, cache_len + prompt_len), dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.model(input_ids=input_ids, past_key_values=cache, position_ids=position_ids,
                             attention_mask=attention_mask, use_cache=True)
        first_logits = out.logits[:, -1, :]
        scores = [first_logits] if capture_confidence else []
        first_token = self._sample_next_token(first_logits)
        first_id = int(first_token.item())
        if first_id in self._eos_ids:
            return Decoded(out.past_key_values, [], scores)
        if max_new_tokens <= 1:
            return Decoded(out.past_key_values, [first_id], scores)
        handoff_mask = torch.ones((1, cache_len + prompt_len + 1), dtype=torch.long, device=self.device)
        with torch.no_grad():
            gen_out = self.model.generate(
                input_ids=first_token, past_key_values=out.past_key_values, attention_mask=handoff_mask,
                max_new_tokens=max_new_tokens - 1, use_cache=True, return_dict_in_generate=True,
                output_scores=capture_confidence, **self.config.generation_kwargs)
        if capture_confidence:
            scores.extend(gen_out.scores)
        return Decoded(gen_out.past_key_values, gen_out.sequences[0].tolist(), scores)

    def _decode_whole_prompt(self, input_ids: torch.Tensor, max_new_tokens: int, capture_confidence: bool) -> Decoded:
        """The legacy decode: generate() over the whole prompt, so the penalty also covers the prompt."""
        with torch.no_grad():
            gen_out = self.model.generate(
                input_ids=input_ids, max_new_tokens=max_new_tokens, use_cache=True, return_dict_in_generate=True,
                output_scores=capture_confidence, **self.config.generation_kwargs)
        scores = list(gen_out.scores) if capture_confidence else []
        return Decoded(gen_out.past_key_values, gen_out.sequences[0, input_ids.shape[1]:].tolist(), scores)

    def _with_stop_tail(self, kv_tuple: tuple, gen_ids: List[int]) -> Tuple[tuple, dict]:
        """D3: feed the turn's last sampled token and its stop token, so the relayed cache ends with a stop token."""
        tail, capped = relay_tail(gen_ids, self._eos_ids, self.tokenizer.eos_token_id)
        cache_len = int(kv_tuple[0][0].shape[2])
        position_ids = torch.arange(cache_len, cache_len + len(tail), device=self.device).unsqueeze(0)
        attention_mask = torch.ones((1, cache_len + len(tail)), dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.model(input_ids=torch.tensor([tail], device=self.device),
                             past_key_values=self._to_dynamic_cache(kv_tuple), position_ids=position_ids,
                             attention_mask=attention_mask, use_cache=True)
        entry = {"capped": capped, "appended_token_ids": list(tail), "cache_len_before": cache_len}
        return self._to_tuple(out.past_key_values), entry

    def _run_child_v2(self, question: str, passage_group: List[str]) -> ChildTurn:
        """A child's turn with the protocol switches: D1 (hop 0 scope) picks the decode, D3 adds the stop token."""
        switches = self.config.switches
        user_content = self._child_user_content(question, passage_group)
        input_ids = self._build_prompt_ids(self.config.child_system_prompt, user_content)
        max_new = self.config.child_max_new_tokens
        if switches.fix_d1_hop0:
            decoded = self._decode_primed(input_ids, None, max_new, False)
        else:
            decoded = self._decode_whole_prompt(input_ids, max_new, False)
        kv = self._to_tuple(decoded.cache)
        d3_entry = None
        if switches.fix_d3:
            kv, d3_entry = self._with_stop_tail(kv, decoded.gen_ids)
        text = self.tokenizer.decode(decoded.gen_ids, skip_special_tokens=True)
        return ChildTurn(kv=kv, text=text, prompt_ids=input_ids[0].tolist(), gen_ids=decoded.gen_ids, d3=d3_entry)

    def child_forward_calls(self, turn: ChildTurn) -> List[List[int]]:
        """The forward calls that built a child's cache (prompt, each generated token but the last, the D3 tail), as
        the on-demand donor pool stores them (lakv/on_demand_pool.py). Needs D3 and the D1 hop 0 decode."""
        switches = self.config.switches
        if not (switches.fix_d3 and switches.fix_d1_hop0):
            raise ValueError("an on-demand donor pool needs fix_d3 and fix_d1_hop0")
        tail, _capped = relay_tail(turn.gen_ids, self._eos_ids, self.tokenizer.eos_token_id)
        calls = [list(turn.prompt_ids)]
        calls.extend([token] for token in turn.gen_ids[:-1])
        calls.append(tail)
        return calls

    def _aggregator_system_prompt(self) -> str:
        """D4: the neutral prompt, true in every arm; otherwise the original one."""
        switches = self.config.switches
        if self.config.task == "options":
            return mmlu_pro.options_aggregator_prompt(switches.d4_wording)
        if switches.fix_d4:
            return neutral_aggregator_prompt(switches.d4_wording)
        return self.config.aggregator_system_prompt

    def _relayed_text(self, text: str) -> str:
        """D7 with D3: a child's text goes into the aggregator's message followed by its stop token, as the cache does."""
        switches = self.config.switches
        if switches.fix_d7 and switches.fix_d3:
            return text + self.tokenizer.decode([self.tokenizer.eos_token_id])
        return text

    def _without_leading_bos(self, input_ids: torch.Tensor) -> torch.Tensor:
        """D3: a prompt that follows a cache has no BOS of its own (Qwen has no BOS, so nothing changes for it)."""
        kept = strip_leading_bos(input_ids[0].tolist(), self.tokenizer.bos_token_id)
        if len(kept) == input_ids.shape[1]:
            return input_ids
        return torch.tensor([kept], device=input_ids.device, dtype=input_ids.dtype)

    def _aggregate_v2(self, question: str, merged_kv: Optional[tuple], child_texts: List[str]
                      ) -> Tuple[Decoded, torch.Tensor]:
        """The aggregator's turn with the protocol switches. merged_kv is None when no cache is relayed (the none arm,
        or the text channel). Returns the decode and the exact prompt ids."""
        switches = self.config.switches
        text_channel = self.config.return_channel == "text"
        if text_channel:
            findings = "\n\n".join(f"Sub-agent {i}: {self._relayed_text(t)}" for i, t in enumerate(child_texts))
            user_content = f"{findings}\n\nQuestion: {question}"
        else:
            user_content = f"{self._agg_prefix}Question: {question}"
        input_ids = self._build_prompt_ids(self._aggregator_system_prompt(), user_content)
        if merged_kv is not None and switches.fix_d3:
            input_ids = self._without_leading_bos(input_ids)
        if merged_kv is not None:
            primed = True
        elif text_channel:
            primed = switches.fix_d7
        else:
            primed = switches.fix_d1_receivers
        max_new = self.config.aggregator_max_new_tokens
        capture = self.config.capture_confidence
        if primed:
            return self._decode_primed(input_ids, merged_kv, max_new, capture), input_ids
        return self._decode_whole_prompt(input_ids, max_new, capture), input_ids

    def stream_ids(self, question: str, children: List[dict]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Diagnostic arm fanin_text_ids: the token stream the merged cache stands for, as plain input ids.

        `children` are the saved agent records of the two children (prompt_ids and gen_ids, as _agent_record logs them).
        The stream is child 0's turn (prompt, generated tokens, stop token), then child 1's, then the aggregator's own
        prompt, built exactly as _aggregate_v2 builds it after a cache (no leading BOS). Returns (whole stream, the
        aggregator prompt alone), both shaped (1, length)."""
        switches = self.config.switches
        if not switches.fix_d3:
            raise ValueError("fanin_text_ids needs fix_d3: the cache it stands for ends each turn with its stop token")
        if self.config.aggregator_sees_passages:
            raise ValueError("fanin_text_ids is defined for an aggregator that sees no passages")
        stream: List[int] = []
        for child in children:
            stream.extend(relayed_turn_ids(child["prompt_ids"], child["gen_ids"], self._eos_ids,
                                           self.tokenizer.eos_token_id))
        prompt = self._build_prompt_ids(self._aggregator_system_prompt(), f"Question: {question}")
        prompt = self._without_leading_bos(prompt)
        whole = torch.cat([torch.tensor([stream], device=prompt.device, dtype=prompt.dtype), prompt], dim=1)
        return whole, prompt

    def run_from_stream(self, question: str, children: List[dict]) -> RecursiveRunResult:
        """Diagnostic arm fanin_text_ids: the aggregator decodes after the stream as ordinary input ids, with no cache.

        Same decode as the real arm (_decode_primed: one forward pass over the input, the first token unpenalised, then
        generate() on the generated tokens only), only the cache is empty and the stream is part of the input."""
        whole, _prompt = self.stream_ids(question, children)
        decoded = self._decode_primed(whole, None, self.config.aggregator_max_new_tokens, self.config.capture_confidence)
        answer = self.tokenizer.decode(decoded.gen_ids, skip_special_tokens=True)
        confidence = stats_from_logits(decoded.scores) if self.config.capture_confidence else None
        agents = [dict(child) for child in children]
        agents.append(self._agent_record(len(children), "aggregator", whole[0].tolist(), decoded.gen_ids, answer, 0,
                                         self.config.aggregator_max_new_tokens))
        return RecursiveRunResult(answer=answer, child_texts=[child["output"] for child in children],
                                  hop_stats=[], confidence=confidence, agents=agents)

    def run_from_stream_joint(self, question: str, children: List[dict], layout) -> RecursiveRunResult:
        """Experiment 1 (lakv/fanin_joint.py): the fanin_text_ids stream in one forward pass, with the layout's
        positions and attention mask, then the same decode as every other arm (first token unpenalised, then
        generate() on the generated tokens). The hidden child-sink slots stay hidden for every generated token."""
        from lakv.fanin_joint import hidden_slots, joint_allowed, joint_position_ids, stream_attention_override

        whole, prompt = self.stream_ids(question, children)
        prompt_len = int(prompt.shape[1])
        lengths = [len(relayed_turn_ids(child["prompt_ids"], child["gen_ids"], self._eos_ids,
                                        self.tokenizer.eos_token_id)) for child in children]
        n = int(whole.shape[1])
        if sum(lengths) + prompt_len != n:
            raise RuntimeError(f"stream length {n} != children {lengths} + prompt {prompt_len}")
        allowed = joint_allowed(lengths, prompt_len, layout)
        hidden = hidden_slots(lengths, layout.hide_child_sinks)
        position_ids = joint_position_ids(lengths, prompt_len, layout.positions).to(self.device).unsqueeze(0)
        max_new = self.config.aggregator_max_new_tokens
        capture = self.config.capture_confidence
        with stream_attention_override(self.model, allowed, hidden) as fired:
            with torch.no_grad():
                out = self.model(input_ids=whole, past_key_values=DynamicCache(), position_ids=position_ids,
                                 attention_mask=torch.ones((1, n), dtype=torch.long, device=self.device),
                                 use_cache=True)
            first_logits = out.logits[:, -1, :]
            scores = [first_logits] if capture else []
            first_token = self._sample_next_token(first_logits)
            gen_ids = [int(first_token.item())]
            if gen_ids[0] in self._eos_ids:
                gen_ids = []
            elif max_new > 1:
                with torch.no_grad():
                    gen_out = self.model.generate(
                        input_ids=first_token, past_key_values=out.past_key_values,
                        attention_mask=torch.ones((1, n + 1), dtype=torch.long, device=self.device),
                        max_new_tokens=max_new - 1, use_cache=True, return_dict_in_generate=True,
                        output_scores=capture, **self.config.generation_kwargs)
                if capture:
                    scores.extend(gen_out.scores)
                gen_ids = gen_out.sequences[0].tolist()
        if fired["prefill"] != 1:
            raise RuntimeError(f"the joint-stream mask was applied to {fired['prefill']} prefills, expected 1")
        answer = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        confidence = stats_from_logits(scores) if capture else None
        agents = [dict(child) for child in children]
        agents.append(self._agent_record(len(children), "aggregator", whole[0].tolist(), gen_ids, answer, 0, max_new))
        joint_log = {"mode": "joint_stream", "positions": layout.positions, "shared_sink": layout.shared_sink,
                     "hide_child_sinks": layout.hide_child_sinks, "child_lens": lengths, "prompt_len": prompt_len,
                     "hidden_slots": [list(span) for span in hidden], "decode_forwards_masked": fired["decode"]}
        return RecursiveRunResult(answer=answer, child_texts=[child["output"] for child in children],
                                  hop_stats=[], audit_logs=[joint_log], confidence=confidence, agents=agents)

    # ── paper 2: merge strategies on the real arm's saved children ────────────
    #
    # docs/paper2/FRAMEWORK.md. Each strategy changes ONLY how the children's caches reach the aggregator. The
    # children are not generated again: their caches are rebuilt from the real arm's logged ids by replaying the exact
    # forward calls that built them (child_forward_calls + rebuild_cache, the same replay the on-demand donor pool
    # checksums), so every strategy sees bit-identical child content and "concat" must reproduce the real arm.

    def rebuild_child_kv(self, child: dict) -> tuple:
        """A child's relayed cache, rebuilt from its logged prompt_ids and gen_ids by replaying its forward calls."""
        from lakv.donor_traces import rebuild_cache
        turn = ChildTurn(kv=None, text=child.get("output", ""), prompt_ids=list(child["prompt_ids"]),
                         gen_ids=list(child["gen_ids"]))
        return rebuild_cache(self.model, self.child_forward_calls(turn), self.device)

    def child_keep_positions(self, question: str, child: dict, child_idx: int, cache_len: int, mode: str,
                             frac: float) -> Tuple[List[int], dict]:
        """Wave A (R-064): the positions of one saved child's cache that survive pruning, and what was kept.

        The child's cache holds exactly the tokens of its forward calls, in order, so position j is token j of that stream.
        "top" scores the prompt tokens by the attention the child's answer region pays to them (one eager forward pass)."""
        from lakv.context_ablation import answer_to_context_scores, select_positions, splice_counts
        from lakv.fanin_prune import PRUNE_MODES, random_seed
        if mode not in PRUNE_MODES:
            raise ValueError(f"prune mode must be one of {PRUNE_MODES}, got {mode!r}")
        turn = ChildTurn(kv=None, text="", prompt_ids=list(child["prompt_ids"]), gen_ids=list(child["gen_ids"]))
        token_ids = [token for call in self.child_forward_calls(turn) for token in call]
        if len(token_ids) != cache_len:
            raise RuntimeError(f"child {child_idx}: its forward calls hold {len(token_ids)} tokens, its cache {cache_len}")
        prompt_len = len(child["prompt_ids"])
        scores, seed = None, None
        if mode == "top":
            scores = answer_to_context_scores(self.model, token_ids, prompt_len, self.device)
        else:
            seed = random_seed(self.config.audit_donor_seed, question_key(question), child_idx, frac)
        keep = select_positions(prompt_len, cache_len, mode, scores, frac=frac, seed=seed)
        return keep, splice_counts(prompt_len, cache_len, keep)

    def run_merge_from_saved(self, question: str, children: List[dict], strategy: str,
                             bias: float = 0.0, reverse_children: bool = False, prune: Optional[str] = None,
                             prune_frac: float = 0.0, compression: Optional[str] = None,
                             hide_child_sinks: int = 0) -> RecursiveRunResult:
        """The aggregator's turn after merging the saved children's caches with `strategy` (MERGE_STRATEGIES).

        reverse_children: merge the same children in the order (c_K-1, ..., c0) (the ACL order-invariance arms). Only the
        merge input order changes; the logged agents keep their original order, and merge_log["child_order"] says which
        saved child went into each merge slot.

        prune ("top" or "random", with prune_frac): cut every child's cache before merging (lakv/fanin_prune.py).

        compression: a KVCompressor mode applied to each child's cache separately before the merge (R-067).
        With both, the quantized caches are pruned.

        hide_child_sinks (Experiment 1, RESULTS_LOG R-094): the aggregator may not attend to the first h slots of
        children 1..K-1 (child 0 keeps its own). Positions and cache contents are unchanged; the slots are masked in
        every layer for the whole decode, as block_bias masks its spans."""
        if strategy not in MERGE_STRATEGIES:
            raise ValueError(f"unknown merge strategy {strategy!r} (have {MERGE_STRATEGIES})")
        if prune is not None:
            from lakv.fanin_prune import PRUNE_STRATEGIES
            if strategy not in PRUNE_STRATEGIES:
                raise ValueError(f"pruning is defined for {PRUNE_STRATEGIES}, not {strategy!r}")
        switches = self.config.switches
        if not (switches.fix_d3 and switches.fix_d1_hop0):
            raise ValueError("merge strategies replay the children's caches, which needs fix_d3 and fix_d1_hop0")
        if self.config.aggregator_sees_passages:
            raise ValueError("merge strategies are defined for an aggregator that sees no passages")
        order = list(reversed(range(len(children)))) if reverse_children else list(range(len(children)))
        merge_children = [children[i] for i in order]
        kvs = [self.rebuild_child_kv(child) for child in merge_children]
        sizes = None
        if compression is not None:
            quantized = [quantize_child_kv(kv, compression) for kv in kvs]
            kvs = [q[0] for q in quantized]
            sizes = {"compression": compression, "original_bytes": sum(q[1] for q in quantized),
                     "compressed_bytes": sum(q[2] for q in quantized)}
        if strategy == "reencode_evidence":
            kvs = [slice_kv(kv, len(child["prompt_ids"])) for kv, child in zip(kvs, merge_children)]
        lengths = [int(kv[0][0].shape[2]) for kv in kvs]
        prune_log = None
        if prune is None:
            extra = merge_extra_shifts(strategy, lengths, bias)
            merged = self.merge_child_kv(kvs, rope_theta=self._get_rope_theta(), extra_shifts=extra)
        else:
            from lakv.fanin_prune import merge_pruned_kv
            kept = [self.child_keep_positions(question, child, i, length, prune, prune_frac)
                    for i, child, length in zip(order, merge_children, lengths)]
            keeps = [keep for keep, _counts in kept]
            prune_log = {"mode": prune, "frac": prune_frac, "full_cache_lens": lengths,
                         "per_child": [counts for _keep, counts in kept]}
            lengths = [len(keep) for keep in keeps]
            extra = merge_extra_shifts(strategy, lengths, bias)
            merged = merge_pruned_kv(kvs, keeps, self._get_rope_theta(), extra_shifts=extra)

        findings = None
        if strategy in ("reencode", "reencode_evidence"):
            findings = [child.get("output", "") for child in merge_children]
        layer_spans = None
        if strategy == "block_bias":
            layer_spans = block_bias_spans(lengths, bias, self.model.config.num_hidden_layers)
        sink_spans = []
        if hide_child_sinks:
            from lakv.fanin_joint import hidden_slots
            if strategy == "block_bias":
                raise ValueError("hide_child_sinks is not combined with block_bias")
            sink_spans = hidden_slots(lengths, hide_child_sinks)
            if sink_spans:
                layer_spans = {layer: list(sink_spans) for layer in range(self.model.config.num_hidden_layers)}

        from lakv.span_mask import relay_span_mask
        with relay_span_mask(self.model, layer_spans):
            decoded, prompt_ids = self._aggregate_with_findings(question, merged, findings)
        answer = self.tokenizer.decode(decoded.gen_ids, skip_special_tokens=True)
        confidence = stats_from_logits(decoded.scores) if self.config.capture_confidence else None
        agents = [dict(child) for child in children]
        agents.append(self._agent_record(len(children), "aggregator", prompt_ids[0].tolist(), decoded.gen_ids,
                                         answer, sum(lengths), self.config.aggregator_max_new_tokens))
        merge_log = {"mode": "merge", "strategy": strategy, "bias": bias if strategy == "block_bias" else None,
                     "gap": int(bias) if strategy == "right_gap" else None,
                     "child_cache_lens": lengths, "extra_shifts": extra, "child_order": order,
                     "reencoded_findings": findings is not None}
        if hide_child_sinks:
            merge_log["hide_child_sinks"] = hide_child_sinks
            merge_log["hidden_slots"] = [list(span) for span in sink_spans]
        if prune_log is not None:
            merge_log["prune"] = prune_log
        if sizes is not None:
            merge_log.update(sizes)
        return RecursiveRunResult(answer=answer, child_texts=[child.get("output", "") for child in children],
                                  hop_stats=[], audit_logs=[merge_log], confidence=confidence, agents=agents)

    def _aggregate_with_findings(self, question: str, merged_kv: tuple, findings: Optional[List[str]]
                                 ) -> Tuple[Decoded, torch.Tensor]:
        """The kv-arm aggregator turn (as _aggregate_v2 builds it after a cache), optionally with the children's texts
        written into its message the way the text arm writes them. With findings, those tokens are encoded fresh
        AFTER the merged cache, so they attend to every child's cache."""
        if findings is None:
            user_content = f"Question: {question}"
        else:
            listed = "\n\n".join(f"Sub-agent {i}: {self._relayed_text(t)}" for i, t in enumerate(findings))
            user_content = f"{listed}\n\nQuestion: {question}"
        input_ids = self._build_prompt_ids(self._aggregator_system_prompt(), user_content)
        input_ids = self._without_leading_bos(input_ids)
        return (self._decode_primed(input_ids, merged_kv, self.config.aggregator_max_new_tokens,
                                    self.config.capture_confidence), input_ids)

    def _agent_record(self, index: int, role: str, prompt_ids: List[int], gen_ids: List[int], output: str,
                      relayed_cache_len: int, max_new_tokens: int) -> dict:
        """What the log needs of one agent: its exact prompt (ids and text), generated ids, output and token budget."""
        prompt = self.tokenizer.decode(prompt_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return {"agent": index, "role": role, "prompt": prompt, "prompt_ids": list(prompt_ids),
                "gen_ids": list(gen_ids), "output": output, "relayed_cache_len": relayed_cache_len,
                "max_new_tokens": max_new_tokens}

    def _merged_kv(self, merge_order_kvs: List[tuple], n_children: int, gap_deltas: Dict[int, int]) -> tuple:
        """The merged cache the aggregator continues from. shift_control only moves the keys."""
        extra_shifts = None
        if gap_deltas:
            # shift_control: real children, but with the RELATIVE geometry a length-matched donor
            # of length L_d would have produced. The aggregator sits at the real merged length;
            # a donor run would put it at sum(L_j + d_j), so each child's keys are moved by
            # (sum of earlier deltas) - (sum of all deltas): same query-key distances, real content.
            order = list(reversed(range(n_children))) if self.config.reverse_child_merge_order else list(range(n_children))
            ds = [gap_deltas.get(i, 0) for i in order]
            total = sum(ds)
            extra_shifts = [sum(ds[:c]) - total for c in range(n_children)]
        return self.merge_child_kv(merge_order_kvs, rope_theta=self._get_rope_theta(), extra_shifts=extra_shifts)

    def _finish_v2(self, question: str, child_turns: List[ChildTurn], merge_order_kvs: List[tuple],
                   gap_deltas: Dict[int, int], hop_stats: List[RecursiveHopStat],
                   audit_logs: List[dict]) -> RecursiveRunResult:
        """The aggregator's turn and the result, under protocol v2. Every agent is logged with its exact prompt."""
        channel = self.config.return_channel
        if channel not in ("kv", "text"):
            raise ValueError(f"Unknown return_channel: {channel!r}")
        merged_kv = None
        if channel == "kv" and self._should_use_injected_kv(merge_order_kvs):
            merged_kv = self._merged_kv(merge_order_kvs, len(merge_order_kvs), gap_deltas)
        child_texts = [turn.text for turn in child_turns]
        decoded, prompt_ids = self._aggregate_v2(question, merged_kv, child_texts)
        answer = self.tokenizer.decode(decoded.gen_ids, skip_special_tokens=True)
        confidence = stats_from_logits(decoded.scores) if self.config.capture_confidence else None

        agents = [self._agent_record(i, "child", turn.prompt_ids, turn.gen_ids, turn.text, 0,
                                     self.config.child_max_new_tokens)
                  for i, turn in enumerate(child_turns)]
        merged_len = int(merged_kv[0][0].shape[2]) if merged_kv is not None else 0
        agents.append(self._agent_record(len(child_turns), "aggregator", prompt_ids[0].tolist(), decoded.gen_ids,
                                         answer, merged_len, self.config.aggregator_max_new_tokens))
        return RecursiveRunResult(answer=answer, child_texts=child_texts, hop_stats=hop_stats,
                                  audit_logs=audit_logs, confidence=confidence, agents=agents)

    def run(self, question: str, passages: List[str]) -> RecursiveRunResult:
        self._agg_prefix = (
            "Passages:\n" + "\n\n".join(passages) + "\n\n"
            if self.config.aggregator_sees_passages else ""
        )
        groups = self._split(passages)
        child_kvs: List[tuple] = []
        child_texts: List[str] = []
        hop_stats: List[RecursiveHopStat] = []
        v2 = self._uses_protocol_v2()
        child_turns: List[ChildTurn] = []

        for i, group in enumerate(groups):
            if not group:
                continue
            if v2:
                turn = self._run_child_v2(question, group)
                child_turns.append(turn)
                kv, text, seq_len = turn.kv, turn.text, int(turn.kv[0][0].shape[2])
            else:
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
                pool = self.config.record_audit_pool
                if getattr(pool, "records_forward_calls", False):
                    pool.add(i, question_key(question), kv, question_text=question,
                             forward_calls=self.child_forward_calls(child_turns[-1]))
                else:
                    pool.add(i, question_key(question), kv, question_text=question)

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
                        seed_random=self.config.switches.fix_d11,
                    )
                    child_kvs[target_idx] = substituted_kv
                    audit_logs.append({"agent_idx": target_idx, **audit_log} if new_mode else audit_log)

        merge_order_kvs = list(reversed(child_kvs)) if self.config.reverse_child_merge_order else child_kvs

        if v2:
            return self._finish_v2(question, child_turns, merge_order_kvs, gap_deltas, hop_stats, audit_logs)

        cc = self.config.capture_confidence
        reasoning_text = ""
        if self.config.return_channel == "kv":
            if self._should_use_injected_kv(merge_order_kvs):
                merged_kv = self._merged_kv(merge_order_kvs, len(child_kvs), gap_deltas)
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
