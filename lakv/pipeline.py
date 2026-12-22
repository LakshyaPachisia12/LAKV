"""
LAKV Module 5: LAKVPipeline

Thin orchestrator — connects profile → selector → compressor → corrector
into a 3-agent forward-pass pipeline. Zero compression / selection logic here.

Transformers 4.36+ stores past_key_values as DynamicCache, not raw tuples.
Conversion helpers:
  _to_tuple  : DynamicCache → plain tuple of (K, V) pairs  (after forward)
  _to_dynamic_cache : plain tuple → DynamicCache           (before injection)
"""

import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from transformers import DynamicCache

from lakv.calibration_profiler import LayerProfile
from lakv.layer_selector import LayerSelector, SelectionMask
from lakv.kv_compressor import KVCompressor, KVMessage
from lakv.offset_corrector import OffsetCorrector
from lakv.anchor_table import (AnchorTable, compute_base_kv, question_key as make_key,
                               require_unscaled_rope)
from lakv.cache_corruption import hidden_mask_from_log, hidden_mask_from_ranges
from lakv.regions import SENDER_SUFFIX_REGION, sender_suffix_span
from lakv.causal_audit import DonorUnavailable, KVAuditPool, apply_causal_audit
from lakv.confidence import ConfidenceStats, stats_from_logits
from lakv.b1 import hop_stream_ids, restream_ids
from lakv.filler import FILLER_MODES, filler_token_ids
from lakv.protocol import relay_tail, strip_leading_bos


# Synthetic (non-eval) few-shot exemplars for the Reasoner: demonstrate
# restating each given number before using it, to counter the model's
# tendency to misread/substitute numbers later in its own reasoning. Three
# exemplars covering distinct operation shapes (subtract-then-multiply,
# percentage increase, multi-entity multiplicative scaling) so the pattern
# generalizes rather than just being memorized for one problem shape.
_REASONER_FEWSHOT_EXAMPLES: List[Tuple[str, str]] = [
    (
        "A bakery bakes 45 loaves of bread each morning. It sells 12 loaves to a "
        "cafe and donates 8 loaves to a shelter. It sells the rest at $3 per "
        "loaf. How much money does the bakery make from the remaining loaves?",
        "Step 1: The bakery bakes 45 loaves (given: 45 loaves baked).\n"
        "Step 2: It sells 12 loaves to a cafe (given: 12 loaves to cafe).\n"
        "Step 3: It donates 8 loaves to a shelter (given: 8 loaves donated).\n"
        "Step 4: Loaves remaining = 45 - 12 - 8 = 25.\n"
        "Step 5: Price per loaf is $3 (given: $3 per loaf).\n"
        "Step 6: Revenue = 25 * 3 = 75.\n"
        "#### 75",
    ),
    (
        "A painting costs $200. After restoration it is worth 150% more than "
        "its original price. How much is the painting worth after restoration?",
        "Step 1: The painting's original price is $200 (given: $200 original price).\n"
        "Step 2: The value increase is 150% of the original price (given: 150% more).\n"
        "Step 3: Increase in value = 200 * 1.50 = 300.\n"
        "Step 4: Value after restoration = original price + increase = 200 + 300 = 500.\n"
        "#### 500",
    ),
    (
        "Mia has 5 marbles. Noah has 3 times as many marbles as Mia. Liam has "
        "twice as many marbles as Noah. How many marbles do Mia, Noah, and "
        "Liam have together?",
        "Step 1: Mia has 5 marbles (given: 5 marbles).\n"
        "Step 2: Noah has 3 times as many as Mia (given: 3 times Mia's amount) "
        "= 3 * 5 = 15.\n"
        "Step 3: Liam has twice as many as Noah (given: 2 times Noah's amount) "
        "= 2 * 15 = 30.\n"
        "Step 4: Total = 5 + 15 + 30 = 50.\n"
        "#### 50",
    ),
]


from lakv.extra_prompts import extra_prompt_sets  # noqa: E402


# Reasoner/Verifier/Finalizer system prompts, keyed by dataset. GSM8K's set is
# arithmetic-specific ("mathematical," "calculation," a final number);
# HotpotQA's set is reading-comprehension-specific (identify supporting
# sentences in the given context, verify the answer is actually grounded in
# them, output a short text span instead of a number).
PROMPT_SETS: Dict[str, List[str]] = {
    "gsm8k": [
        (
            "You are a mathematical reasoning assistant. Solve the problem step "
            "by step, showing each calculation explicitly. Before using any "
            "number from the question in a calculation, first restate it "
            "exactly as given in the question, so you don't accidentally "
            "substitute a different value. Continue until you reach the final "
            "answer."
        ),
        (
            "You are a critical verification agent. "
            "You have access to a prior agent's reasoning in your context. "
            "Go through each step and check the arithmetic carefully. "
            "If any step is wrong or incomplete, recompute it correctly. "
            "Then state the corrected final answer explicitly as a number."
        ),
        (
            "You are the final answer agent. "
            "You have the full reasoning and verification in your context. "
            "Output exactly one line in this format: The answer is <number>. "
            "Do not add explanation, units, or any other text."
        ),
    ],
    "hotpotqa": [
        (
            "You are a careful reading-comprehension assistant. Read the given "
            "context passages and the question, identify the specific "
            "sentence(s) that answer it, and state a draft answer with a "
            "brief justification quoting the supporting sentence(s). Before "
            "stating your answer, first quote the exact sentence(s) from the "
            "context word-for-word, so you don't rely on a misremembered or "
            "paraphrased detail."
        ),
        (
            "You are a critical verification agent. "
            "You have access to a prior agent's draft answer and reasoning in "
            "your context. Check whether the draft answer is directly "
            "supported by the context passages given. If it is not supported, "
            "or is contradicted by the passages, correct it. Then state the "
            "corrected answer explicitly."
        ),
        (
            "You are the final answer agent. "
            "You have the full reasoning and verification in your context. "
            "Output exactly one line in this format: The answer is: <answer>. "
            "The answer should be a short word or phrase copied from the "
            "context, not a full sentence. Do not add explanation or any "
            "other text."
        ),
    ],
}
# 2WikiMultihopQA uses the exact same prompt set as HotpotQA, not a near-
# duplicate copy: both datasets hand the pipeline a context+question blob in
# the identical "Context:\n...\n\nQuestion: ..." shape (see run.py's
# load_2wikimultihopqa), so the HotpotQA prompts' reading-comprehension
# instructions apply unchanged. Deliberately a reference, not a rewritten
# literal, so this can never silently drift from HotpotQA's own prompts.
PROMPT_SETS["2wikimultihopqa"] = PROMPT_SETS["hotpotqa"]

# Condition-invariant ("neutral") HotpotQA prompts, 2026-11-25 reassessment
# (docs/reassessment/PROMPT_MANIFEST.md). The original Verifier/Finalizer
# prompts assert things that are false under some audit conditions: "You
# have access to a prior agent's draft answer" (false when dropped),
# "supported by the context passages given" and "copied from the context"
# (passages are absent from the receiver's own prompt under _nopass). These
# variants make no claim about what the context holds, so the SAME prompt is
# literally true in real / dropped / mismatched / passage-hidden arms.
# Reasoner is unchanged: it always sees the passages and the question.
# Additional condition only; never substituted into historical configs.
# Known cost: "may or may not contain" can itself make a receiver more
# sceptical of a real cache, so compare arms WITHIN a prompt set only.
PROMPT_SETS["hotpotqa_neutral"] = [
    PROMPT_SETS["hotpotqa"][0],
    (
        "You are a verification agent working on the question below. Your "
        "context may or may not include earlier work on this question by "
        "another agent. If it does, check that work against whatever "
        "evidence you have and correct it if it is not supported. Then state "
        "your answer to the question explicitly."
    ),
    (
        "You are the final answer agent for the question below. Your context "
        "may or may not include earlier reasoning by other agents. Output "
        "exactly one line in this format: The answer is: <answer>. The "
        "answer should be a short word or phrase, not a full sentence. Do "
        "not add explanation or any other text."
    ),
]
# The 2Wiki set is the HotpotQA set (above), so its neutral set is HotpotQA's neutral set. Protocol v2 switch D4
# (--fix_d4) picks "<dataset>_neutral" for every arm; copied from commit 62baedf of feat/mask-relay, not merged.
PROMPT_SETS["2wikimultihopqa_neutral"] = PROMPT_SETS["hotpotqa_neutral"]


# Proposed wording for the B1 control and every other arm comparison (docs/PROTOCOL_V2.md, section 6, point 11). NOT the default:
# --fix_d4 still uses "<dataset>_neutral" until the wording is approved; select these with --d4_wording b1 / b1_explicit.
# "hotpotqa_neutral" says the context may or may not include "earlier work ON THIS QUESTION": literally true in every arm (a modal
# sentence), but in a wrong-donor arm the context does hold earlier work, about ANOTHER question, so the sentence implies something
# it is not. The b1 wording drops "on this question" and leaves everything else as it was. The explicit wording says the topic
# openly, as a possibility, which is also true in every arm but is itself a hint to the receiver (compare only within a set).
PROMPT_SETS["hotpotqa_neutral_b1"] = [
    PROMPT_SETS["hotpotqa"][0],
    (
        "You are a verification agent working on the question below. Your "
        "context may or may not include earlier work by another agent. If it "
        "does, check that work against whatever evidence you have and correct "
        "it if it is not supported. Then state your answer to the question "
        "explicitly."
    ),
    PROMPT_SETS["hotpotqa_neutral"][2],
]
PROMPT_SETS["hotpotqa_neutral_b1_explicit"] = [
    PROMPT_SETS["hotpotqa"][0],
    (
        "You are a verification agent working on the question below. Your "
        "context may or may not include earlier work by another agent, and "
        "any earlier work in it may or may not be about the question below. "
        "If it does include earlier work about the question below, check that "
        "work against whatever evidence you have and correct it if it is not "
        "supported. Then state your answer to the question explicitly."
    ),
    (
        "You are the final answer agent for the question below. Your context "
        "may or may not include earlier reasoning by other agents, and any "
        "such reasoning may or may not be about the question below. Output "
        "exactly one line in this format: The answer is: <answer>. The "
        "answer should be a short word or phrase, not a full sentence. Do "
        "not add explanation or any other text."
    ),
]
PROMPT_SETS["2wikimultihopqa_neutral_b1"] = PROMPT_SETS["hotpotqa_neutral_b1"]
PROMPT_SETS["2wikimultihopqa_neutral_b1_explicit"] = PROMPT_SETS["hotpotqa_neutral_b1_explicit"]
# MuSiQue: the same "Context: [title] text ... Question:" layout as HotpotQA and 2Wiki (run.py musique_items), so it
# uses the HotpotQA prompts unchanged, as 2Wiki does. A dataset swap, not a prompt change.
for _suffix in ("", "_neutral", "_neutral_b1", "_neutral_b1_explicit"):
    PROMPT_SETS["musique" + _suffix] = PROMPT_SETS["hotpotqa" + _suffix]

# QuALITY and GSM8K: their neutral sets (lakv/extra_prompts.py). The first agent's prompt is the same in every arm.
PROMPT_SETS.update(extra_prompt_sets(PROMPT_SETS["gsm8k"][0]))

D4_WORDINGS = ("neutral", "b1", "b1_explicit")

# RoPE types whose frequencies never depend on the position or the sequence length.
POSITION_INDEPENDENT_ROPE_TYPES = ("default", "llama3")


def neutral_prompt_set(dataset: str, wording: str = "neutral") -> List[str]:
    """The neutral system prompts of `dataset` (protocol v2, D4). Only datasets with a neutral set have one.

    wording: "neutral" (the approved set, the default), "b1" or "b1_explicit" (proposed, see above)."""
    if wording not in D4_WORDINGS:
        raise ValueError(f"d4_wording must be one of {D4_WORDINGS}, got {wording!r}")
    name = f"{dataset}_neutral" if wording == "neutral" else f"{dataset}_neutral_{wording}"
    if name not in PROMPT_SETS:
        raise ValueError(f"--fix_d4: no neutral prompt set for dataset {dataset!r} (have: "
                         f"{sorted(n[:-8] for n in PROMPT_SETS if n.endswith('_neutral'))})")
    return list(PROMPT_SETS[name])


# ─── config / result dataclasses ──────────────────────────────────────────────

@dataclass
class PipelineConfig:
    use_layer_selection: bool       # True for Config C/D/E
    compression_mode: str           # 'none'|'uniform_int8'|'uniform_int4'|'adaptive'
    use_offset_correction: bool     # True for Config E only
    reconstruction_strategy: str    # 'zeros'|'nearest'|'interpolate'
    n_agents: int = 3
    outlier_clipping: bool = False
    clip_percentile: float = 99.5
    # AnchorTable tuning (only consulted when use_offset_correction=True).
    # graceful_degradation=True (default) means a low-confidence/ambiguous
    # anchor match still gets applied as a blended correction rather than
    # rejected outright. Investigation this session (E/E_int8's accuracy gap
    # vs A, n=15 HotpotQA) found the Verifier hedging away answers the
    # Reasoner got right on corrected hops — plausibly correction noise from
    # exactly this kind of low-confidence blend. Set False to instead fall
    # back to uncorrected relay (raw, unshifted KV — same as if the anchor
    # table had missed) whenever confidence/entropy don't clear the bar
    # below, to isolate whether correction QUALITY (not the plumbing, which
    # is now fixed) is the accuracy bottleneck.
    anchor_graceful_degradation: bool = True
    anchor_min_confidence: float = 0.5
    anchor_entropy_threshold: float = 0.3
    # Absolute L2-distance floor on the best anchor candidate's match quality
    # — a check entropy/min_confidence above CANNOT express (they only
    # measure agreement among candidates, and are trivially "perfect" with
    # just one candidate, which is the common case here). None = disabled.
    # See AnchorTable.__init__ / query_correction for the full reasoning.
    anchor_max_distance: Optional[float] = None
    # Diagnostic multiplier on the anchor-derived delta before it's added to
    # the query's own base_kv. 1.0 = full delta (current behavior). 0.0 =
    # delta disabled entirely — pure query base_kv + RoPE position-shift,
    # no anchor-transferred content at all. Added to isolate whether a
    # transferred delta is itself the source of E's post-fix garbage output
    # (n=35 HotpotQA, 2026-09-03/04 investigation) from a separate alignment
    # bug in the RoPE-shift math — NOT meant as a tunable "quality" knob,
    # it's a yes/no diagnostic for whether delta-transfer works at all here.
    anchor_delta_scale: float = 1.0
    profile_path: Optional[str] = None
    # Was 200 (a Kaggle OOM workaround that outlived its reason once moved to a
    # 4090 with headroom to spare). Measured this was truncating the Reasoner/
    # Verifier hops mid-derivation on ~85-90% of questions — checked by
    # tokenizing every hop_texts entry across every result file this session
    # and counting how many land within 5 tokens of the cap. 512 is grounded
    # in single_agent's own raw-answer token-length distribution (same verbose
    # numbered-step style, rarely truncated at its 1536 budget): p90=480,
    # p95=533 tokens across 130 samples. It's a ceiling, not a fixed length —
    # generation still stops early via EOS once actually done.
    intermediate_max_new_tokens: int = 512
    # Kept at 512 (not bumped to single_agent's 1536) deliberately: every
    # existing preset's final hop always goes through the manual KV-injection
    # decode loop (_generate's injection branch), which now samples via
    # _sample_next_token when generation_kwargs["do_sample"] is True — but a
    # longer budget still directly grows peak GPU memory (a longer-lived KV
    # cache on top of the *uncompressed* injected cache for configs like A)
    # and latency regardless of sampling. Bumping this to 1536 OOM'd Config A
    # on this GPU (~14.56GB, near-zero headroom) after 4 samples. Only
    # single_agent's own SingleAgentPipelineConfig.max_new_tokens should use
    # the larger budget, since it never carries an injected cache forward
    # with real sampling.
    final_max_new_tokens: int = 512
    # Greedy by default: real eval harnesses only use sampling when paired with
    # self-consistency (multi-sample majority voting), never bare for a single
    # generation — see LAKV_V2_RUN_GUIDE session notes. temperature/top_p still
    # set to Qwen's own recommended values (its generation_config.json) so
    # they're correct whenever do_sample is turned back on (e.g. self-consistency).
    #
    # repetition_penalty=1.05 (Qwen2.5's own generation_config.json default,
    # and what single_agent/text_agent have always implicitly used, since
    # they call model.generate() without overriding it) is set explicitly
    # here now. An earlier fix in this file forced this to 1.0 (off) to
    # resolve an inconsistency between the fast generate() path (which
    # silently inherited the model's 1.05 default) and the manual per-token
    # loop (which had no repetition-penalty logic at all) — "off everywhere"
    # made the two paths consistent, but left every KV-relay hop with zero
    # protection against greedy-decoding repetition loops. Confirmed this
    # bit in practice: checked every hop that hit the 512-token cap under
    # config D and found every single one degenerating into a repeated
    # token/phrase loop ("/licensed/licensed/licensed...",
    # "and and unequivocally, and and unequivocally...") rather than
    # genuinely long reasoning — config A, working from full (uncompressed)
    # context, never hit this once in the same run, but D's degraded,
    # layer-selected context made the model measurably more prone to it.
    # Fix: apply the SAME modest penalty consistently on both paths instead
    # of disabling it on both — see _sample_next_token for the manual loop's
    # side of this.
    generation_kwargs: Dict[str, object] = field(default_factory=lambda: {
        "do_sample": False,
        "temperature": 0.7,
        "top_p": 0.8,
        "num_beams": 1,
        "repetition_penalty": 1.05,
    })
    print_raw_outputs: bool = False
    anchor_channel_key: str = "solver_to_finalizer"
    # Phase 1 of the research-extensions plan (causal audit): substitutes the
    # KV handed to the next agent with a zeroed / moment-matched-random /
    # held-out-mismatched-example version, to test whether accuracy comes
    # from the REAL relayed content or just from having some non-empty cache
    # present. "none" = unchanged behavior (every existing preset). See
    # lakv/causal_audit.py and LAKVPipeline's audit_pool/record_audit_pool
    # constructor args — "mismatched" requires a pre-built KVAuditPool passed
    # as audit_pool at construction time. "dropped" is a distinct control,
    # not implemented in causal_audit.py: it never decompresses or
    # substitutes anything, it simply never injects a cache at all for that
    # hop (see LAKVPipeline._should_inject_kv), isolating whether the
    # receiver needs the relayed content from whether receiving the WRONG
    # real content actively interferes relative to receiving nothing.
    causal_audit_mode: str = "none"
    # Passage-access ablation (paper: tests whether "the receiver has another
    # route to the evidence" is what decides whether the right cache beats
    # none). When False, agents after the first (Verifier/Finalizer) get ONLY
    # the bare question in their own prompt -- the "Context:" passages are
    # removed -- so the relayed cache is their only route to the evidence,
    # as in the fan-in topology. Default True = every existing preset.
    receiver_sees_passages: bool = True
    # Seed for the mismatched-condition donor draw (LAKVPipeline._audit_rng).
    # 0 reproduces every earlier run exactly; other values give independent
    # donor assignments for a donor-robustness check.
    audit_donor_seed: int = 0
    # Opt-in (default off): hide the positions a corruption audit zeroed/padded
    # from attention (mask=0) in the receiving hops. See
    # lakv/cache_corruption.py::hidden_mask_from_log. Config suffix "_maskzero".
    mask_modified_positions: bool = False
    # Opt-in (default None = off, every existing path untouched): hide a region of the relayed
    # chain cache from attention in the receiving hops. "reasoning" hides all generated tokens
    # (-> passage region + system/question tokens stay visible); "passages" hides the passage
    # tokens of the hop-0 prompt. Hidden setting (receiver_sees_passages=False) only.
    # See lakv/regions.py. Config names A_nopass_region_*_only (evaluator.REGION_CONFIGS).
    mask_region: Optional[str] = None
    # Process-level confidence signature (2026-09-18 research audit,
    # generalizing the RLM+KV behavioral signature -- see
    # lakv/confidence.py's module docstring for the full motivation).
    # When True, RunResult.confidence is populated with the Finalizer's
    # mean top-1 token probability / entropy during its own answer
    # generation -- a continuous signal that can resolve real-vs-audited
    # differences EM/F1 can't at this project's sample sizes. Off by
    # default: costs a small amount of extra bookkeeping (output_scores=
    # True on the generate() calls) for no benefit unless actually read.
    capture_confidence: bool = False
    _custom_layer_indices: Optional[List[int]] = None  # ablation: override tier selection
    # Protocol v2 switch D3 (docs/PROTOCOL_V2.md, lakv/protocol.py). Off = exactly the old behaviour. On: every sender's
    # turn is relayed together with its stop token (one extra forward pass, also for capped hops), and a prompt that
    # follows a cache is encoded without a second BOS.
    fix_d3: bool = False
    # Protocol v2 switch D1 (docs/PROTOCOL_V2.md). Off = the old penalty scope: a hop that has no cache to continue
    # (hop 0 always, and any receiver of the none arm) generates through model.generate() on the whole prompt, so its
    # repetition penalty also covers the prompt and its first token is penalised. On: that hop is primed with one
    # forward pass over its prompt and then decodes exactly like a hop that has a cache, so the penalty covers the
    # current turn's generated tokens only and the first token is unpenalised, in every arm.
    fix_d1_hop0: bool = False
    fix_d1_receivers: bool = False
    # Protocol v2 switch D11: the random arm's noise is seeded per (audit seed, question, hop) instead of drawn from the
    # global RNG, so a rerun gives the same noise.
    fix_d11: bool = False
    # Qwen3 thinking mode (docs/PROTOCOL_V2.md, section 7): the chat template leaves the <think> block to the model instead
    # of closing it empty. Only the Qwen3 templates read it; the other models ignore it. Off = the old behaviour.
    enable_thinking: bool = False
    # B1 (lakv/b1.py, logs/B1_DESIGN.md). b1: every receiver hop records the length of the stream it is handed (cache positions, and
    # tokens after a decode and encode), and a pool pre-pass stores each relayed stream's token ids with its cache. relay_channel
    # "text_stream": instead of a cache the receiver gets that stream decoded to text and encoded again, then its own prompt.
    # Needs fix_d3 (the stream convention). Off / "cache" = exactly the old behaviour.
    b1: bool = False
    relay_channel: str = "cache"
    # Off by default: the exemplars measurably grow the Reasoner's prompt (and
    # therefore its KV cache — Config A's KV/hop went 37.6MB -> 56.7MB with
    # this on), inflating A-E's reported transmission cost for an accuracy
    # effect that wasn't statistically distinguishable from noise at the
    # sample sizes tested. Mechanism kept available — pass
    # use_reasoner_few_shot=True explicitly to opt back in.
    use_reasoner_few_shot: bool = False
    reasoner_few_shot_examples: List[Tuple[str, str]] = field(
        default_factory=lambda: list(_REASONER_FEWSHOT_EXAMPLES)
    )
    # Which PROMPT_SETS entry to fall back to when system_prompts isn't given
    # explicitly. Only consulted in __post_init__ below — passing
    # system_prompts explicitly (e.g. the two_agent bench prompts in
    # evaluator.py) always wins, dataset is ignored in that case.
    dataset: str = "gsm8k"
    system_prompts: Optional[List[str]] = None
    # Novelty wave (RESULTS_LOG R-096 to R-099, lakv/novelty_arms.py). All None = exactly the old behaviour.
    # agent0_max_new_tokens: the sender's own token cap (0 = it generates nothing and relays its prompt cache only).
    # agent0_task: the sender answers the named task instead of the question (SENDER_TASKS), passages unchanged.
    # agent0_system_suffix: appended to the sender's system prompt only.
    # band_layers + band_op: on every relayed hop, change only these layers of the cache ("wrong": take them from the
    #   audit's length-matched donor; "zero10": zero the last 10% of positions in them).
    agent0_max_new_tokens: Optional[int] = None
    agent0_task: Optional[str] = None
    agent0_system_suffix: str = ""
    band_layers: Optional[Tuple[int, ...]] = None
    band_op: Optional[str] = None

    def __post_init__(self):
        if self.system_prompts is None:
            self.system_prompts = list(PROMPT_SETS[self.dataset])
        if (self.band_layers is None) != (self.band_op is None):
            raise ValueError("band_layers and band_op go together")
        if self.band_op not in (None, "wrong", "zero10"):
            raise ValueError(f"band_op must be wrong or zero10, got {self.band_op!r}")


@dataclass
class HopStat:
    agent_idx: int
    original_mb: float
    compressed_mb: float
    compression_ratio: float
    n_layers_transmitted: int
    n_layers_total: int             # 28
    latency_seconds: float = 0.0    # wall-clock time for this hop's generation call only


@dataclass
class RunResult:
    answer: str
    hop_stats: List[HopStat]
    total_bytes_transmitted: int
    total_compressed_mb: float
    total_original_mb: float
    overall_compression_ratio: float
    hop_texts: List[str]            # decoded text per intermediate hop; hop_texts[0] is the Reasoner
    finalizer_latency_seconds: float = 0.0  # wall-clock time for the last agent's generation call only
    confidence: Optional[ConfidenceStats] = None  # only set when PipelineConfig.capture_confidence


# ─── pipeline ─────────────────────────────────────────────────────────────────

class LAKVPipeline:
    """Multi-agent KV-cache relay pipeline for Qwen2.5-7B."""

    def __init__(self, model, tokenizer, config: PipelineConfig, device: str = "cuda",
                 custom_layer_indices: Optional[List[int]] = None,
                 audit_pool: Optional["KVAuditPool"] = None,
                 record_audit_pool: Optional["KVAuditPool"] = None,
                 donor_source=None):
        """audit_pool: a pre-built KVAuditPool to sample "mismatched" held-out
        substitutes from — required when config.causal_audit_mode ==
        "mismatched", ignored otherwise. record_audit_pool: when given, every
        hop's REAL (pre-substitution) relayed KV is recorded into this pool
        instead of being used for an audit substitution — used only during
        the held-out pre-pass that BUILDS a pool (config.causal_audit_mode
        should be "none" in that case). Never pass both at once for the same
        run: audit_pool consumes held-out data, record_audit_pool produces
        it, and mixing them on one pipeline would let a "mismatched" run
        silently repopulate its own pool from the questions it's scoring.
        """
        if audit_pool is not None and record_audit_pool is not None:
            raise ValueError(
                "Pass at most one of audit_pool (consume, for scored 'mismatched' runs) "
                "or record_audit_pool (produce, for the held-out pre-pass) — never both."
            )
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        self._check_switch_support(config, tokenizer)
        self.last_run_d3_log: List[dict] = []
        self.N_LAYERS = model.config.num_hidden_layers
        self.audit_pool = audit_pool
        self.record_audit_pool = record_audit_pool
        # Matched-donor audit modes (docs/matched_donor_design.md; UNTESTED ON
        # GPU). donor_source: object with .fetch(...) for length_matched /
        # matched_passages / matched_wrong_answer / self_replay.
        # _run_trace / _last_generated_ids are write-only side channels filled
        # during run(): they never influence generation.
        self.donor_source = donor_source
        self._run_trace: Dict[int, dict] = {}
        self._last_generated_ids: List[int] = []
        self._audit_rng = random.Random(getattr(config, "audit_donor_seed", 0))

        # load profile if provided
        self.profile: Optional[LayerProfile] = None
        if config.profile_path:
            self.profile = LayerProfile.load(config.profile_path)

        # sub-modules
        self.selector: Optional[LayerSelector] = None
        effective_custom = custom_layer_indices or config._custom_layer_indices
        if effective_custom is not None:
            # Ablation: build a synthetic profile with Tier 1 = custom indices, Tier 3 = rest
            self.selector = LayerSelector._from_custom_indices(effective_custom, self.N_LAYERS)
        elif config.use_layer_selection and self.profile:
            self.selector = LayerSelector(self.profile)

        self.verbose = getattr(config, 'verbose', False)

        self.compressor = KVCompressor(
            mode=config.compression_mode,
            profile=self.profile if config.compression_mode == "adaptive" else None,
            outlier_clipping=config.outlier_clipping,
            clip_percentile=config.clip_percentile,
        )
        self.last_run_offset_logs: List[Dict[str, int]] = []

        self.anchor_table: Optional[AnchorTable] = None
        self.corrector: Optional[OffsetCorrector] = None
        if config.use_offset_correction:
            self.anchor_table = AnchorTable(
                max_size=20,
                entropy_threshold=config.anchor_entropy_threshold,
                min_confidence=config.anchor_min_confidence,
                graceful_degradation=config.anchor_graceful_degradation,
                max_distance=config.anchor_max_distance,
                delta_scale=config.anchor_delta_scale,
            )
            self.corrector = OffsetCorrector(anchor_table=self.anchor_table)

        self._eos_ids = self._get_stop_token_ids()
        self._current_agent_idx = 0   # set by run() for the hop being generated (read by the D1 scope check)
        # D2: cache length per agent index (None for agent 0) that run() last handed each receiver, and, for a
        # filler arm, the lengths to build the filler caches with (set by the evaluator before every run()).
        self.last_run_relay_lens: List[Optional[int]] = []
        self.filler_lengths: Optional[List[Optional[int]]] = None
        # B1: the shared donor record of the current question (hop -> entry of lakv.b1.build_donor_record), set by the evaluator
        # before run() for the wrong arms; and, per receiver hop, the stream length in cache positions and in re-encoded tokens.
        self.b1_donor: Optional[Dict[int, dict]] = None
        self.last_run_b1: Dict[int, dict] = {}

    def _filler_cache(self, agent_idx: int) -> Optional[tuple]:
        """D2: a cache of neutral filler tokens, as long as the real arm's cache for this hop (None if that is 0)."""
        mode = self.config.causal_audit_mode
        if self.filler_lengths is None or self.filler_lengths[agent_idx] is None:
            raise ValueError(f"{mode}: no real-arm cache length for hop {agent_idx} (filler_lengths not set)")
        length = int(self.filler_lengths[agent_idx])
        ids = filler_token_ids(self.tokenizer, mode, length)
        if len(ids) == 0:
            return None
        with torch.no_grad():
            out = self.model(input_ids=torch.tensor([ids], device=self.device), use_cache=True)
        self.last_run_audit_logs.append({"agent_idx": agent_idx, "mode": mode, "filler_len": length})
        return self._to_tuple(out.past_key_values)

    def _prime_without_cache(self) -> bool:
        """D1: should the current hop, which has no cache to continue, prime-then-decode like a cache hop?"""
        if self._current_agent_idx == 0:
            return self.config.fix_d1_hop0
        if self.config.relay_channel == "text_stream":
            return True   # B1: a text-stream receiver always decodes with the penalty over its own generated tokens only
        return self.config.fix_d1_receivers

    def _donor_forward_calls(self, agent_idx: int) -> Optional[List[List[int]]]:
        """The forward calls behind the cache handed to this hop, for an on-demand donor pool (lakv/on_demand_pool.py).

        None without fix_d3 and fix_d1_hop0: the calls are only known for hops that prime on the prompt and then add
        the D3 tail."""
        if not (self.config.fix_d3 and self.config.fix_d1_hop0):
            return None
        from lakv.on_demand_pool import forward_calls
        return forward_calls(self._run_trace, agent_idx, self._eos_ids, self.tokenizer.eos_token_id)

    def _donor_stream_ids(self, agent_idx: int) -> List[int]:
        """B1, wrong text arm: the token ids of this hop's donor stream, from the shared donor record and the pool's sidecar."""
        entry = (self.b1_donor or {}).get(agent_idx)
        if entry is None:
            raise DonorUnavailable(f"no shared donor record for hop {agent_idx}")
        if "unavailable" in entry:
            raise DonorUnavailable(entry["unavailable"], {"mode": "length_matched", "agent_idx": agent_idx, **entry})
        ids = self.donor_source.pool.load_entry_ids(agent_idx, entry["order"])
        self.last_run_audit_logs.append({
            "agent_idx": agent_idx, "mode": "length_matched", "channel": "text_stream", "skipped": False,
            "donor_question_key": entry["key"], "donor_pool_order": entry["order"],
            "donor_cache_len": entry["donor_cache_len"], "donor_text_len": entry["donor_text_len"],
            "target_cache_len": entry["target_cache_len"], "target_text_len": entry["target_text_len"],
            "n_eligible": entry["n_eligible"], "pool_size": entry["pool_size"], "handling": "shared_donor_record"})
        return ids

    def _text_stream_input(self, agent_idx: int, prompt_ids: torch.Tensor,
                           own_stream: Optional[List[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """B1: the receiver's whole input in the text-stream channel, and its own prompt alone (for the trace).

        stream (the question's own, or the donor's in the wrong arm) -> decode -> encode -> then the receiver's prompt, which
        carries no BOS of its own because the stream's first token is the sequence's BOS (D3)."""
        if self.config.causal_audit_mode == "length_matched":
            stream = self._donor_stream_ids(agent_idx)
        else:
            stream = own_stream
        prompt = strip_leading_bos(prompt_ids[0].tolist(), self.tokenizer.bos_token_id)
        ids = restream_ids(self.tokenizer, stream) + prompt
        return (torch.tensor([ids], device=self.device, dtype=prompt_ids.dtype),
                torch.tensor([prompt], device=self.device, dtype=prompt_ids.dtype))

    def _cache_and_length(self, injected_kv_tuple: Optional[tuple]) -> Tuple[DynamicCache, int]:
        """The cache a hop continues from and its length. No injected cache = an empty cache of length 0 (D1)."""
        if injected_kv_tuple is None:
            return DynamicCache(), 0
        return self._to_dynamic_cache(injected_kv_tuple), injected_kv_tuple[0][0].shape[2]

    def _without_leading_bos(self, input_ids: torch.Tensor) -> torch.Tensor:
        """input_ids without a leading BOS token (D3). Unchanged for tokenizers that have no BOS (Qwen)."""
        kept = strip_leading_bos(input_ids[0].tolist(), self.tokenizer.bos_token_id)
        if len(kept) == input_ids.shape[1]:
            return input_ids
        return torch.tensor([kept], device=input_ids.device, dtype=input_ids.dtype)

    def _relay_stop_token(self, kv_tuple: tuple,
                          hidden_positions: Optional[torch.Tensor] = None) -> Tuple[tuple, dict]:
        """D3: feed the sender's last sampled token and its stop token through the model, so the relayed turn ends with
        a stop token. One extra forward pass, the same in every arm.

        The cache a finished generation returns holds every generated token except the last sampled one. A turn that
        ended on a stop token needs that token fed; a turn that hit the token cap needs its last content token and then
        a stop token (lakv.protocol.relay_tail). Positions continue from the cache length (no position offset).

        hidden_positions (_maskzero): the cache positions this hop could not attend to, from the start of the cache.
        These tokens must not attend to them either. Their position ids do not change.
        """
        tail, capped = relay_tail(self._last_generated_ids, self._eos_ids, self.tokenizer.eos_token_id)
        cache_len = int(kv_tuple[0][0].shape[2])
        cache = self._to_dynamic_cache(kv_tuple)
        input_ids = torch.tensor([tail], device=self.device)
        position_ids = torch.arange(cache_len, cache_len + len(tail), device=self.device).unsqueeze(0)
        attention_mask = torch.ones((1, cache_len + len(tail)), dtype=torch.long, device=self.device)
        if hidden_positions is not None:
            attention_mask, _extra = self._apply_hidden_mask(
                attention_mask, hidden_positions, int(hidden_positions.shape[0]), 0)
        with torch.no_grad():
            out = self.model(input_ids=input_ids, past_key_values=cache, position_ids=position_ids,
                             attention_mask=attention_mask, use_cache=True)
        entry = {"capped": capped, "appended_token_ids": list(tail), "cache_len_before": cache_len}
        return self._to_tuple(out.past_key_values), entry

    @staticmethod
    def _check_switch_support(config: "PipelineConfig", tokenizer) -> None:
        """Refuse protocol switches that this pipeline cannot honour (nothing is checked when every switch is off)."""
        if config.relay_channel not in ("cache", "text_stream"):
            raise ValueError(f"relay_channel must be 'cache' or 'text_stream', got {config.relay_channel!r}")
        if config.b1 and not config.fix_d3:
            raise ValueError("b1 needs fix_d3: the relayed stream is the D3 stream (stop tokens, one BOS)")
        if config.relay_channel == "text_stream":
            if not config.b1:
                raise ValueError("relay_channel 'text_stream' needs b1")
            if config.causal_audit_mode not in ("none", "length_matched"):
                raise ValueError("a text-stream arm is the real arm or the length-matched wrong arm only, "
                                 f"not {config.causal_audit_mode!r}")
            if config.use_offset_correction or config.use_layer_selection or config.compression_mode != "none":
                raise ValueError("a text-stream arm is defined for the uncompressed chain A only")
        if not config.fix_d3:
            return
        if config.use_offset_correction or config.mask_region not in (None, SENDER_SUFFIX_REGION):
            raise ValueError("fix_d3 is not supported with offset correction or region masking")
        if tokenizer.eos_token_id is None:
            raise ValueError("fix_d3 needs tokenizer.eos_token_id (the stop token appended to capped turns)")

    def _get_stop_token_ids(self) -> set:
        """All valid end-of-turn token ids for this model.

        The manual greedy-decode loops below can't use model.generate(), which
        normally reads model.generation_config.eos_token_id (often a list, e.g.
        Qwen's chat end token <|im_end|> alongside <|endoftext|>) automatically.
        Checking only tokenizer.eos_token_id misses those, so decoding runs past
        the model's real stop point and starts hallucinating a new chat turn.
        """
        ids = set()
        gen_eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        if gen_eos is not None:
            ids.update(gen_eos if isinstance(gen_eos, (list, tuple, set)) else [gen_eos])
        if self.tokenizer.eos_token_id is not None:
            ids.add(self.tokenizer.eos_token_id)
        return ids

    @staticmethod
    def _should_inject_kv(kv_message: Optional["KVMessage"], causal_audit_mode: str) -> bool:
        """Whether this hop should decompress and inject the upstream KV
        cache at all.

        False whenever there is nothing to inject in the first place
        (kv_message is None -- always true for the Reasoner's own first
        hop, agent_idx 0) or when the "dropped" causal-audit control is
        active. "dropped" is deliberately different from
        zeroed/random/mismatched (lakv/causal_audit.py): those substitute
        an already-decompressed cache with something else; this simulates
        there being no upstream relay at all for that hop, so the receiver
        falls through to the same native no-past_key_values generation
        path the Reasoner already always uses. Extracted as its own method
        so this specific decision is directly unit-testable without a
        model (see tests/test_dropped_kv_control.py).
        """
        return kv_message is not None and causal_audit_mode != "dropped"

    # ── public API ────────────────────────────────────────────────────────

    def run(self, question: str, receiver_question: Optional[str] = None) -> RunResult:
        """Execute the 3-agent pipeline and return the final answer.

        receiver_question (relay-necessity curve, lakv/necessity_curve.py; UNTESTED ON GPU): when
        given, agents >= 1 (the receivers) use it as their user content instead of `question`, so
        they can be shown fewer passages while the sender (agent 0) still sees all of them. The
        default None leaves behavior byte-identical to before. Conflicts with
        receiver_sees_passages=False (that mode already replaces the receivers' content).
        """
        if receiver_question is not None and not self.config.receiver_sees_passages:
            raise ValueError("receiver_question conflicts with receiver_sees_passages=False "
                             "(_nopass); use one or the other")
        hop_stats: List[HopStat] = []
        hop_texts: List[str] = []
        kv_message: Optional[KVMessage] = None
        selection_mask: Optional[SelectionMask] = None
        pending_position_offset = 0
        total_bytes = 0
        answer = ""
        confidence: Optional[ConfidenceStats] = None
        finalizer_latency = 0.0
        q_key = make_key(question)
        hidden_now: Optional[torch.Tensor] = None     # opt-in mask (mask_modified_positions)
        hidden_carry: Optional[torch.Tensor] = None
        if self.config.mask_modified_positions and self.config.use_offset_correction:
            raise ValueError("mask_modified_positions is not supported with offset correction")
        self.last_run_offset_logs = []
        self.last_run_audit_logs: List[dict] = []
        self.last_run_d3_log = []
        self.last_run_relay_lens = [None] * self.config.n_agents
        self.last_run_b1 = {}
        self._run_trace = {}

        # Compute base KV (no-prefix) once per question for anchor table updates
        base_kv: Optional[tuple] = None
        base_hidden: Optional[torch.Tensor] = None
        if self.anchor_table is not None:
            base_kv, base_hidden = compute_base_kv(
                self.model, self.tokenizer, question, self.device)

        n_agents = self.config.n_agents
        prompts = self.config.system_prompts

        text_stream = self.config.relay_channel == "text_stream"
        for agent_idx in range(n_agents):
            self._current_agent_idx = agent_idx
            input_ids = self._agent_input_ids(question, agent_idx, receiver_question=receiver_question)
            trace_prompt_ids: Optional[torch.Tensor] = None
            own_stream: Optional[List[int]] = None
            if self.config.b1 and agent_idx > 0:
                own_stream = hop_stream_ids(self._run_trace, agent_idx, self._eos_ids, self.tokenizer.eos_token_id)
                self.last_run_b1[agent_idx] = {"cache_len": len(own_stream),
                                               "text_len": len(restream_ids(self.tokenizer, own_stream))}
            if text_stream and agent_idx > 0:
                input_ids, trace_prompt_ids = self._text_stream_input(agent_idx, input_ids, own_stream)

            is_last = (agent_idx == n_agents - 1)

            # ── decompress + inject KV from previous agent ───────────
            injected_kv_tuple: Optional[tuple] = None
            hidden_now = None
            if kv_message is not None and self.config.causal_audit_mode in FILLER_MODES:
                injected_kv_tuple = self._filler_cache(agent_idx)
            elif self._should_inject_kv(kv_message, self.config.causal_audit_mode):
                decompressed = self.compressor.decompress(kv_message, device=self.device)

                if self.selector and selection_mask is not None:
                    decompressed = self.selector.reconstruct(
                        decompressed,
                        selection_mask,
                        strategy=self.config.reconstruction_strategy,
                    )

                # ── Phase 1 causal audit hook ─────────────────────────
                # record_audit_pool: building a held-out pool (pre-pass) —
                # capture the REAL relayed KV, no substitution happens here
                # (causal_audit_mode should be "none" whenever this is set).
                if self.record_audit_pool is not None:
                    extra = {}
                    if getattr(self.record_audit_pool, "records_forward_calls", False):
                        extra["forward_calls"] = self._donor_forward_calls(agent_idx)
                    if own_stream is not None and getattr(self.record_audit_pool, "records_stream_ids", False):
                        self.record_audit_pool.add(agent_idx, q_key, decompressed, question_text=question,
                                                   stream_ids=own_stream, text_len=self.last_run_b1[agent_idx]["text_len"],
                                                   **extra)
                    else:
                        self.record_audit_pool.add(agent_idx, q_key, decompressed, question_text=question, **extra)

                real_before_audit = decompressed
                if self.config.causal_audit_mode != "none":
                    decompressed, audit_log = apply_causal_audit(
                        mode=self.config.causal_audit_mode,
                        real_kv=decompressed,
                        agent_idx=agent_idx,
                        question_key=q_key,
                        pool=self.audit_pool,
                        rng=self._audit_rng,
                        donor_source=self.donor_source,
                        context={"pipeline": self, "question": question},
                        audit_seed=getattr(self.config, "audit_donor_seed", 0),
                        seed_random=self.config.fix_d11,
                    )
                    self.last_run_audit_logs.append({"agent_idx": agent_idx, **audit_log})
                    if self.config.mask_modified_positions:
                        hidden_now = hidden_mask_from_log(
                            audit_log, carried=hidden_carry, device=self.device)
                        self.last_run_audit_logs[-1]["mask_n_hidden"] = int(hidden_now.sum().item())

                if self.config.band_layers is not None:
                    decompressed = self._apply_band(decompressed, real_before_audit, agent_idx)

                if self.config.mask_region is not None:
                    from lakv.regions import region_ranges
                    if hidden_now is not None or self.config.causal_audit_mode != "none":
                        raise ValueError("mask_region cannot be combined with an audit mode or _maskzero")
                    _clen = int(decompressed[0][0].shape[2])
                    if self.config.mask_region == SENDER_SUFFIX_REGION:
                        # R-118: hide only the sender's system suffix (hop-0 prompt); works with visible passages and D3
                        _rng = [sender_suffix_span(self.tokenizer, self._run_trace[0]["prompt_ids"],
                                                   self.config.agent0_system_suffix)]
                    else:
                        if self.config.receiver_sees_passages:
                            raise ValueError("mask_region is defined for the hidden setting (receiver_sees_passages=False) only")
                        _rng = region_ranges(self.config.mask_region, self._run_trace, agent_idx, self.tokenizer, _clen)
                    hidden_now = hidden_mask_from_ranges(_clen, _rng, device=self.device)
                    self.last_run_audit_logs.append({
                        "agent_idx": agent_idx, "mode": "region", "region_masked": self.config.mask_region,
                        "cache_len": _clen, "ranges": [list(map(int, r)) for r in _rng],
                        "mask_n_hidden": int(hidden_now.sum().item())})

                injected_kv_tuple = decompressed
            elif kv_message is not None:
                # causal_audit_mode == "dropped": a real upstream cache
                # exists at this hop but is deliberately never decompressed,
                # reconstructed, or substituted — injected_kv_tuple stays at
                # its default None above, exactly as if this hop had no
                # predecessor at all. Logged here, specifically outside the
                # branch above, since that branch is exactly what this
                # condition causes _should_inject_kv to skip.
                self.last_run_audit_logs.append({"agent_idx": agent_idx, "mode": "dropped"})

            if injected_kv_tuple is not None:
                self.last_run_relay_lens[agent_idx] = int(injected_kv_tuple[0][0].shape[2])

            if self.config.fix_d3 and injected_kv_tuple is not None:
                # D3: a prompt that follows a cache is encoded without a second BOS. A prompt with no cache before it
                # (the none arm) is the start of its sequence and keeps its BOS.
                input_ids = self._without_leading_bos(input_ids)

            if is_last:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                _t0 = time.perf_counter()
                answer, confidence = self._generate(
                    input_ids,
                    injected_kv_tuple,
                    max_new_tokens=self.config.final_max_new_tokens,
                    position_offset=pending_position_offset,
                    receiver_prompt_len=input_ids.shape[1],
                    capture_confidence=self.config.capture_confidence,
                    hidden_positions=hidden_now,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                finalizer_latency = time.perf_counter() - _t0

            else:
                # Intermediate agent: generate reasoning, KV includes generated tokens
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                _t0 = time.perf_counter()
                raw_kv_tuple, agent_hidden, hop_text = self._generate_intermediate_with_hidden(
                    input_ids,
                    injected_kv_tuple,
                    max_new=(self.config.agent0_max_new_tokens
                             if agent_idx == 0 and self.config.agent0_max_new_tokens is not None
                             else self.config.intermediate_max_new_tokens),
                    position_offset=pending_position_offset,
                    receiver_prompt_len=input_ids.shape[1],
                    hidden_positions=hidden_now,
                )
                if self.config.fix_d3 and not text_stream:
                    raw_kv_tuple, d3_entry = self._relay_stop_token(raw_kv_tuple, hidden_positions=hidden_now)
                    self.last_run_d3_log.append({"agent_idx": agent_idx, **d3_entry})
                if hidden_now is not None:
                    # this hop's output cache = [injected | prompt | generated]; the
                    # hidden prefix stays hidden for the next hop (real_* arms only)
                    hidden_carry = torch.nn.functional.pad(
                        hidden_now, (0, int(raw_kv_tuple[0][0].shape[2]) - int(hidden_now.shape[0])), value=False)
                else:
                    hidden_carry = None
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                hop_latency = time.perf_counter() - _t0
                hop_texts.append(hop_text)
                _inj_len_for_trace = injected_kv_tuple[0][0].shape[2] if injected_kv_tuple is not None else 0
                self._run_trace[agent_idx] = {
                    "prompt_ids": (trace_prompt_ids if trace_prompt_ids is not None else input_ids)[0].tolist(),
                    "gen_ids": list(self._last_generated_ids),
                    "cache_gen_len": int(raw_kv_tuple[0][0].shape[2] - _inj_len_for_trace - input_ids.shape[1]),
                }
                pending_position_offset = 0
                if text_stream:
                    continue   # B1: nothing is relayed as a cache; the next hop builds its text from the trace

                # Populate anchor table with this agent's observation
                if self.anchor_table is not None and base_kv is not None:
                    channel_key = (
                        self.config.anchor_channel_key
                        if self.config.n_agents == 2 else f"agent_{agent_idx}"
                    )
                    # Where THIS hop's own reasoning begins within raw_kv_tuple
                    # — everything injected (if any) plus this agent's own
                    # prompt tokens, before it started generating. Without
                    # this, update() defaults to using the FULL length
                    # (including the just-generated reasoning), which shifts
                    # its comparison window by however many reasoning tokens
                    # were produced — comparing base_kv (bare question) against
                    # a window that's offset into or past the reasoning text
                    # instead of the same context+question content. That
                    # misalignment was baked into every delta this session,
                    # independent of how the delta later gets applied — the
                    # likely reason delta-transfer kept corrupting output even
                    # after fixing what it gets added to and how it's aligned.
                    injected_len = injected_kv_tuple[0][0].shape[2] if injected_kv_tuple is not None else 0
                    hop_prompt_seq_len = injected_len + input_ids.shape[1]
                    self.anchor_table.update(
                        q_key, channel_key, base_kv, raw_kv_tuple, agent_hidden,
                        prompt_seq_len=hop_prompt_seq_len,
                        rope_theta=self._get_rope_theta())

                # layer selection
                tier_info: Optional[Dict[int, int]] = None
                if self.selector:
                    filtered_kv, selection_mask = self.selector.select(raw_kv_tuple)
                    tier_info = selection_mask.tier_per_kept_layer
                    n_transmitted = len(selection_mask.kept_layer_indices)
                else:
                    filtered_kv = raw_kv_tuple
                    selection_mask = None
                    n_transmitted = self.N_LAYERS

                # compression
                kv_message = self.compressor.compress(
                    filtered_kv,
                    tier_info=tier_info,
                    layer_indices=(selection_mask.kept_layer_indices if selection_mask else None),
                )

                # anchor-table offset correction
                if self.corrector and base_hidden is not None:
                    receiver_id = (
                        self.config.anchor_channel_key
                        if self.config.n_agents == 2 else f"agent_{agent_idx + 1}"
                    )
                    sender_seq_len = raw_kv_tuple[0][0].shape[2]
                    receiver_prompt_len = self._prompt_len_for_agent(
                        question, prompts, agent_idx + 1
                    )
                    kv_message, was_corrected = self.corrector.correct(
                        kv_message,
                        sender_seq_len=sender_seq_len,
                        receiver_prompt_len=receiver_prompt_len,
                        question=question,
                        channel_key=receiver_id,
                        query_hidden=base_hidden,
                        real_kv=filtered_kv,
                        real_kv_layer_indices=(selection_mask.kept_layer_indices if selection_mask else None),
                        device=self.device,
                        rope_theta=self._get_rope_theta(),
                    )
                    if self.corrector.last_offset_log:
                        self.last_run_offset_logs.append(dict(self.corrector.last_offset_log))
                    if was_corrected:
                        # Must match anchor_table.py's own target_shift exactly
                        # (target_prompt_len - corrected_seq_len): that's the
                        # amount the corrected cache's RoPE encoding was
                        # shifted by, so it's also the amount the receiver's
                        # NEW tokens need to continue from. The old code used
                        # last_offset_log["applied_offset"] here instead — a
                        # completely different quantity (sender_seq_len -
                        # receiver_prompt_len, computed before the anchor
                        # lookup even ran) that was also applied on cache
                        # MISSES (was_corrected=False), silently shifting an
                        # otherwise-uncorrected, correctly-positioned cache.
                        # This double inconsistency (wrong formula + applied
                        # even without a correction) is the likely cause of
                        # Config E's collapse to near-random accuracy despite
                        # the RoPE-forwarding and reject-gate fixes already
                        # applied this session.
                        corrected_seq_len = kv_message.layers[0].shape[2]
                        pending_position_offset = max(receiver_prompt_len - corrected_seq_len, 0)

                total_bytes += kv_message.compressed_bytes
                if self.verbose:
                    print(f"    [KV] Transmitting {len(kv_message.layers)} layers "
                          f"| Original: {kv_message.original_bytes / 1e6:.2f} MB "
                          f"| Compressed: {kv_message.compressed_bytes / 1e6:.2f} MB "
                          f"| Ratio: {kv_message.compression_ratio:.2f}x")
                hop_stats.append(HopStat(
                    agent_idx=agent_idx,
                    original_mb=kv_message.original_bytes / 1e6,
                    compressed_mb=kv_message.compressed_bytes / 1e6,
                    compression_ratio=kv_message.compression_ratio,
                    n_layers_transmitted=n_transmitted,
                    n_layers_total=self.N_LAYERS,
                    latency_seconds=hop_latency,
                ))

        if self.config.print_raw_outputs:
            print(f"\n[RAW OUTPUT Agent {n_agents-1}] {answer}\n")

        total_orig = sum(h.original_mb for h in hop_stats)
        total_comp = sum(h.compressed_mb for h in hop_stats)

        return RunResult(
            answer=answer,
            hop_stats=hop_stats,
            total_bytes_transmitted=total_bytes,
            total_compressed_mb=total_comp,
            total_original_mb=total_orig,
            overall_compression_ratio=total_orig / max(total_comp, 1e-9),
            hop_texts=hop_texts,
            finalizer_latency_seconds=finalizer_latency,
            confidence=confidence,
        )

    def _apply_band(self, audited: tuple, real: tuple, agent_idx: int) -> tuple:
        """Exp 5: restrict a change to the configured layers. 'wrong': `audited` is the donor cache the audit chose
        (the config must be a *_audit_length_matched one); only the band's layers come from it. 'zero10': `real` with the
        last 10% of positions zeroed in the band only."""
        from lakv.novelty_arms import patch_band, zero_tail_in_band
        layers = self.config.band_layers
        if self.config.band_op == "wrong":
            if self.config.causal_audit_mode == "none":
                raise ValueError("band_op='wrong' needs a donor: use a *_audit_length_matched config")
            mixed = patch_band(real, audited, layers)
        else:
            if self.config.causal_audit_mode != "none":
                raise ValueError("band_op='zero10' patches the real cache: use an audit-free config")
            mixed = zero_tail_in_band(real, layers, 10)
        self.last_run_audit_logs.append({"agent_idx": agent_idx, "mode": f"band_{self.config.band_op}",
                                         "band_layers": list(layers), "cache_len": int(real[0][0].shape[2]),
                                         "donor_len": int(audited[0][0].shape[2])})
        return mixed

    def _agent_input_ids(self, question: str, agent_idx: int, system_suffix: str = "",
                         receiver_question: Optional[str] = None) -> torch.Tensor:
        """The chat-templated prompt ids agent `agent_idx` receives for `question`.

        Code moved verbatim from run() (so run() and the donor-trace rebuild
        use one definition of "the standard prompt"). system_suffix is for
        DONOR GENERATION ONLY (matched_wrong_answer's "defend X" line): run()
        never passes it, and caches are always rebuilt without it.

        receiver_question (relay-necessity curve, lakv/necessity_curve.py): when given, agents >= 1
        use it as their user content instead of `question`. Default None = unchanged behaviour.
        """
        prompts = self.config.system_prompts
        system_prompt = prompts[agent_idx] if agent_idx < len(prompts) else prompts[-1]
        if system_suffix:
            system_prompt = system_prompt + system_suffix
        if agent_idx == 0 and self.config.agent0_system_suffix:
            system_prompt = system_prompt + self.config.agent0_system_suffix
        messages = [{"role": "system", "content": system_prompt}]
        if agent_idx == 0 and self.config.use_reasoner_few_shot and self.config.dataset == "gsm8k":
            for exemplar_q, exemplar_a in self.config.reasoner_few_shot_examples:
                messages.append({"role": "user", "content": exemplar_q})
                messages.append({"role": "assistant", "content": exemplar_a})
        if agent_idx >= 1 and not self.config.receiver_sees_passages:
            user_content = self._question_only(question)
        elif agent_idx >= 1 and receiver_question is not None:
            user_content = receiver_question
        else:
            user_content = question
        if agent_idx == 0 and self.config.agent0_task is not None:
            from lakv.novelty_arms import swap_question
            user_content = swap_question(user_content, self.config.agent0_task)
        messages.append({"role": "user", "content": user_content})
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.config.enable_thinking
        )
        return self.tokenizer(
            prompt_text, return_tensors="pt", add_special_tokens=False
        )["input_ids"].to(self.device)

    def _prompt_len_for_agent(self, question: str, prompts: List[str], agent_idx: int) -> int:
        if agent_idx >= self.config.n_agents:
            return 0
        system_prompt = prompts[agent_idx] if agent_idx < len(prompts) else prompts[-1]
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.config.enable_thinking
        )
        prompt_ids = self.tokenizer(
            prompt_text, return_tensors="pt", add_special_tokens=False
        )["input_ids"]
        return int(prompt_ids.shape[1])

    def _get_rope_theta(self) -> float:
        """Read rope_theta from model.config, handling the newer configs that
        nest it under a rope_parameters dict instead of exposing it directly.
        Only used to shift cached keys, which needs unscaled RoPE."""
        require_unscaled_rope(self.model.config)
        if hasattr(self.model.config, 'rope_theta'):
            return self.model.config.rope_theta
        if hasattr(self.model.config, 'rope_parameters'):
            return self.model.config.rope_parameters.get('rope_theta', 1_000_000.0)
        return 1_000_000.0

    def _uses_nondefault_rope_scaling(self) -> bool:
        """True for models whose RoPE frequency isn't a flat theta -- e.g.
        Phi-3.5-mini's LongRoPE (rope_type='longrope'), which switches
        between a 'short_factor' and 'long_factor' scaling array depending
        on whether the true absolute sequence position has crossed
        original_max_position_embeddings.

        Found the hard way: _generate()'s position_offset==0 fast path primes
        the cache with one manual forward() call, then hands decode off to
        model.generate(), which infers the next position from
        past_key_values' length alone. That's fine for a flat theta (Qwen2.5/
        Mistral/Qwen3-8B all have rope_type='default' and this path works
        correctly for all three) -- but LongRoPE needs the true absolute
        position relative to that threshold, which generate() has no way to
        reconstruct across a cache it didn't build from scratch itself. On
        Phi-3.5-mini this silently produced pure word-salad output from the
        Finalizer (the only step that goes through this fast path) while the
        Reasoner/Verifier, which use _generate_intermediate()'s fully manual
        per-token loop instead, stayed completely coherent -- direct
        real-model confirmation the fast path specifically is what breaks,
        not KV relay in general. Any model with non-default rope scaling
        should skip the fast path and use the same manual loop the
        position_offset != 0 branch already falls back to.

        The exception is 'llama3' (Llama-3.1): its frequencies are rescaled once, when the model is built, and never
        depend on the position or the length, so generate() is safe. The manual loop is not safe with D3: it has
        already cached the last token, so D3 relayed that token twice (tests/test_llama3_rope.py).
        """
        rp = getattr(self.model.config, 'rope_parameters', None)
        if rp is not None:
            return rp.get('rope_type', 'default') not in POSITION_INDEPENDENT_ROPE_TYPES
        rope_scaling = getattr(self.model.config, 'rope_scaling', None)
        if rope_scaling is None:
            return False
        rope_type = rope_scaling.get('rope_type', rope_scaling.get('type'))
        return rope_type not in POSITION_INDEPENDENT_ROPE_TYPES

    # ── cache conversion helpers ──────────────────────────────────────────

    @staticmethod
    def _to_tuple(pkv) -> tuple:
        """Convert DynamicCache → plain tuple of (K, V) pairs.

        Uses the stable .to_legacy_cache() API (works in all transformers
        versions that have DynamicCache, from 4.36 through 4.57+).
        Falls through for objects that are already plain tuples.
        """
        if isinstance(pkv, tuple):
            return pkv

        if isinstance(pkv, DynamicCache):
            # Older transformers versions
            if hasattr(pkv, "to_legacy_cache"):
                return pkv.to_legacy_cache()  # returns ((k0,v0),(k1,v1),...)

            # Newer transformers versions expose iteration over layer tuples:
            # (keys, values, optional_sliding_window_tensor)
            layers = []
            for layer in pkv:
                if isinstance(layer, tuple):
                    layers.append((layer[0], layer[1]))
                else:
                    layers.append((layer.keys, layer.values))
            return tuple(layers)

        # Generic fallback for cache-like iterables
        if hasattr(pkv, "__iter__"):
            layers = []
            for layer in pkv:
                if isinstance(layer, tuple):
                    layers.append((layer[0], layer[1]))
                else:
                    layers.append((layer.keys, layer.values))
            if layers:
                return tuple(layers)

        return pkv  # already a tuple

    @staticmethod
    def _to_dynamic_cache(kv_tuple: tuple) -> DynamicCache:
        """Wrap plain (K, V) tuple → DynamicCache for Transformers injection.

        Uses explicit per-layer update() — works in all Transformers versions and
        correctly initialises _seen_tokens to the actual sequence length.
        """
        if isinstance(kv_tuple, DynamicCache):
            return kv_tuple
        cache = DynamicCache()
        for layer_idx, (k, v) in enumerate(kv_tuple):
            cache.update(k, v, layer_idx)
        return cache

    # ── forward / generate ────────────────────────────────────────────────

    def _forward(
        self,
        input_ids: torch.Tensor,
        injected_kv_tuple: Optional[tuple] = None,
        position_offset: int = 0,
        receiver_prompt_len: Optional[int] = None,
    ) -> tuple:
        """model.forward() only — NO text generation. Returns raw (K, V) tuple."""
        kwargs: dict = {"input_ids": input_ids, "use_cache": True}

        if injected_kv_tuple is not None:
            cache = self._to_dynamic_cache(injected_kv_tuple)
            cache_seq_len = injected_kv_tuple[0][0].shape[2]
            # Position MUST start after the injected KV, not at receiver_prompt_len.
            # Using receiver_prompt_len caused positions to overlap with the injected
            # cache tokens → RoPE collision → "!!!!" spam outputs.
            position_start = cache_seq_len + position_offset
            kwargs["past_key_values"] = cache
            kwargs["position_ids"] = torch.arange(
                position_start, position_start + input_ids.shape[1],
                device=self.device,
            ).unsqueeze(0)
            kwargs["attention_mask"] = torch.ones(
                (1, cache_seq_len + input_ids.shape[1]),
                dtype=torch.long, device=self.device,
            )

        with torch.no_grad():
            outputs = self.model(**kwargs)

        return self._to_tuple(outputs.past_key_values)

    def _sample_next_token(self, logits: torch.Tensor, generated_ids: Optional[List[int]] = None) -> torch.Tensor:
        """Pick the next token respecting self.config.generation_kwargs
        (do_sample/temperature/top_p/repetition_penalty), or greedy argmax
        when do_sample is False. The manual KV-injection decode loops below
        can't use model.generate()'s built-in sampling (they inject cache
        from a different agent's prompt, which generate() can't accept - see
        the docstring on _generate) — this reproduces the same behavior
        manually so those loops aren't stuck on pure, unpenalized greedy
        regardless of config. Confirmed via hop_texts inspection this
        session: hop 0 (the Reasoner) goes through this same manual loop even
        though it injects nothing, so being permanently greedy here was
        costing accuracy independent of anything about KV relay itself.

        generated_ids: token ids already produced earlier in THIS hop's
        decode loop (not the prompt) — used for the repetition-penalty term
        below. Standard CTRL-style penalty (matches HF's
        RepetitionPenaltyLogitsProcessor): divide positive logits / multiply
        negative logits for any token already seen. Without this, every
        manual-loop hop (and the single first-token sample before every fast
        generate() handoff) had zero protection against greedy-decoding
        repetition loops — confirmed directly: every hop that hit the
        512-token cap under config D was a degenerate repeated-token/phrase
        loop, not genuine long-form reasoning. See PipelineConfig.
        generation_kwargs for the full story of how this regressed.
        """
        kwargs = self.config.generation_kwargs

        repetition_penalty = float(kwargs.get("repetition_penalty", 1.0))
        if repetition_penalty != 1.0 and generated_ids:
            unique_ids = torch.tensor(sorted(set(generated_ids)), device=logits.device, dtype=torch.long)
            seen = logits[0, unique_ids]
            seen = torch.where(seen < 0, seen * repetition_penalty, seen / repetition_penalty)
            logits = logits.clone()
            logits[0, unique_ids] = seen

        if not kwargs.get("do_sample", False):
            return logits.argmax(-1, keepdim=True)

        temperature = max(float(kwargs.get("temperature", 1.0)), 1e-5)
        top_p = float(kwargs.get("top_p", 1.0))

        probs = torch.softmax(logits.float() / temperature, dim=-1)

        if top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            # Drop tokens once the cumulative mass *before* them already
            # exceeds top_p, so the token that crosses the threshold is kept.
            drop_mask = (cumulative - sorted_probs) > top_p
            sorted_probs = sorted_probs.masked_fill(drop_mask, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
            sampled_sorted_idx = torch.multinomial(sorted_probs, num_samples=1)
            return torch.gather(sorted_idx, -1, sampled_sorted_idx)

        return torch.multinomial(probs, num_samples=1)

    def _apply_hidden_mask(self, mask, hidden, cache_len, position_offset, full_len=None):
        """Opt-in only. Zero `mask` on the injected-cache positions flagged in `hidden`
        (bool [cache_len]). Returns (mask, extra_generate_kwargs). For a generate() handoff
        (full_len given) the extra kwargs carry explicit position_ids: generate() otherwise
        derives positions from mask.cumsum, which would shift every decoded token's RoPE
        position down by the number of hidden positions."""
        if position_offset != 0:
            raise ValueError("hidden-position masking is not supported with a position offset")
        if int(hidden.shape[0]) != cache_len:
            raise ValueError(f"hidden mask length {int(hidden.shape[0])} != injected cache length {cache_len}")
        mask = mask.clone()
        mask[0, :cache_len][hidden.to(mask.device)] = 0
        extra = {}
        if full_len is not None:
            extra["position_ids"] = torch.arange(full_len, device=mask.device).unsqueeze(0)
        return mask, extra

    def _generate(
        self,
        input_ids: torch.Tensor,
        injected_kv_tuple: Optional[tuple] = None,
        max_new_tokens: Optional[int] = None,
        position_offset: int = 0,
        receiver_prompt_len: Optional[int] = None,
        capture_confidence: bool = False,
        hidden_positions: Optional[torch.Tensor] = None,
    ) -> Tuple[str, Optional[ConfidenceStats]]:
        """Run generation for the final agent. Returns (answer_text,
        confidence_stats) -- confidence_stats is None unless
        capture_confidence=True (see lakv/confidence.py).

        When KV is injected from a prior agent, model.generate() can't be called
        directly on the full prompt — its first-call bookkeeping (which tokens
        are "new" vs already covered by past_key_values) assumes input_ids is a
        continuation of whatever produced the cache. When the cache instead came
        from a *different* agent's prompt, that assumption breaks (verified
        against the installed transformers source: it computes
        next_sequence_length = input_ids.shape[1] - past_key_values.get_seq_
        length(), which goes negative here).

        Solution: prime the cache ourselves with one explicit forward() call
        over the full prompt (unavoidable), sample the first token from that,
        then hand the now-self-consistent cache off to generate() for the rest
        of decode — at that point it's just a normal continuation, so
        generate()'s fast path works correctly. Falls back to the fully manual
        per-token loop only for offset-corrected configs (position_offset != 0),
        where generate()'s default position handling doesn't know about the
        custom RoPE-offset trick those configs apply. When there is no KV to
        inject at all, this skips straight to plain model.generate().
        """
        eos_ids = self._eos_ids
        if max_new_tokens is None:
            max_new_tokens = self.config.final_max_new_tokens

        if injected_kv_tuple is None and not self._prime_without_cache():
            # ── No KV injection: standard generate ───────────────────
            # repetition_penalty comes from generation_kwargs (1.05 by
            # default) — see PipelineConfig.generation_kwargs for why this
            # is no longer forced to 1.0.
            with torch.no_grad():
                output_ids = self.model.generate(
                    input_ids=input_ids,
                    max_new_tokens=max_new_tokens,
                    return_dict_in_generate=capture_confidence,
                    output_scores=capture_confidence,
                    **self.config.generation_kwargs,
                )
            if capture_confidence:
                new_tokens = output_ids.sequences[0, input_ids.shape[1]:]
                confidence = stats_from_logits(list(output_ids.scores))
            else:
                new_tokens = output_ids[0, input_ids.shape[1]:]
                confidence = None
            self._last_generated_ids = new_tokens.tolist()
            return self.tokenizer.decode(new_tokens, skip_special_tokens=True), confidence

        # ── KV injection: forward-prime then manual greedy decode ─────
        # (also the path of a hop with no cache when D1 asks for the same decoding as a cache hop)
        cache, cache_seq_len = self._cache_and_length(injected_kv_tuple)
        # Receiver prompt must start AFTER the injected cache (not at receiver_prompt_len).
        position_start = cache_seq_len + position_offset
        prompt_len = input_ids.shape[1]
        position_ids = torch.arange(
            position_start, position_start + prompt_len,
            device=self.device,
        ).unsqueeze(0)
        attention_mask = torch.ones(
            (1, cache_seq_len + prompt_len),
            dtype=torch.long, device=self.device,
        )
        gen_extra = {}
        if hidden_positions is not None:
            attention_mask, gen_extra = self._apply_hidden_mask(
                attention_mask, hidden_positions, cache_seq_len, position_offset)

        # Step 1 — Prime: forward pass with injected KV + full prompt
        with torch.no_grad():
            out = self.model(
                input_ids=input_ids,
                past_key_values=cache,
                position_ids=position_ids,
                attention_mask=attention_mask,
                use_cache=True,
            )
        running_cache = out.past_key_values          # natural DynamicCache
        next_logits   = out.logits[:, -1, :]         # logits for the next token
        cur_pos = position_start + prompt_len

        if position_offset == 0 and not self._uses_nondefault_rope_scaling():
            # position_start == cache_seq_len exactly (no RoPE-offset trick in
            # play), so running_cache's physical length already equals the
            # RoPE position the next token needs. generate() can take over
            # for the rest of decode: sample token 1 ourselves (from the prime
            # step's logits, via the same _sample_next_token used everywhere
            # else), then hand the primed cache off to generate() for tokens
            # 2..max_new_tokens. See _generate_intermediate_with_hidden's
            # matching branch for the full account of why this is safe (and
            # the correction to an earlier, WRONG assumption about omitting
            # attention_mask here — it must be passed, covering the full
            # cache+new-token length, or generate() auto-builds its own
            # length-1 mask that triggers the exact crash this works around).
            first_token = self._sample_next_token(next_logits)
            first_tok_id = first_token.item()
            # First token's logits captured manually (the prime step's own
            # forward pass), since it's sampled before any generate() call
            # exists to report output_scores for it.
            confidence_logits = [next_logits] if (capture_confidence and first_tok_id not in eos_ids) else []
            if first_tok_id in eos_ids or max_new_tokens <= 1:
                generated_ids = [] if first_tok_id in eos_ids else [first_tok_id]
            else:
                handoff_mask = torch.ones((1, cur_pos + 1), dtype=torch.long, device=self.device)
                if hidden_positions is not None:
                    handoff_mask, gen_extra = self._apply_hidden_mask(
                        handoff_mask, hidden_positions, cache_seq_len, position_offset, full_len=cur_pos + 1)
                with torch.no_grad():
                    gen_out = self.model.generate(
                        input_ids=first_token,
                        past_key_values=running_cache,
                        attention_mask=handoff_mask,
                        max_new_tokens=max_new_tokens - 1,
                        use_cache=True,
                        return_dict_in_generate=True,
                        output_scores=capture_confidence,
                        **gen_extra,
                        **self.config.generation_kwargs,
                    )
                generated_ids = gen_out.sequences[0].tolist()
                if capture_confidence:
                    confidence_logits.extend(gen_out.scores)
            confidence = stats_from_logits(confidence_logits) if capture_confidence else None
            self._last_generated_ids = list(generated_ids)
            return self.tokenizer.decode(generated_ids, skip_special_tokens=True), confidence

        # ── position_offset != 0 (offset-corrected configs): keep the exact
        # manual loop — generate() doesn't know about the custom RoPE-offset
        # trick those configs apply, and silently getting that wrong is
        # exactly the kind of bug that already broke Config E once before. ──
        generated: List[int] = []
        confidence_logits: List[torch.Tensor] = []
        for _ in range(max_new_tokens):
            next_token = self._sample_next_token(next_logits, generated_ids=generated)  # (1, 1)
            tok_id = next_token.item()
            if tok_id in eos_ids:
                break
            if capture_confidence:
                confidence_logits.append(next_logits)
            generated.append(tok_id)
            with torch.no_grad():
                out = self.model(
                    input_ids=next_token,
                    past_key_values=running_cache,
                    position_ids=torch.tensor([[cur_pos]], device=self.device),
                    use_cache=True,
                )
            running_cache = out.past_key_values
            next_logits   = out.logits[:, -1, :]
            cur_pos += 1

        confidence = stats_from_logits(confidence_logits) if capture_confidence else None
        self._last_generated_ids = list(generated)
        return self.tokenizer.decode(generated, skip_special_tokens=True), confidence



    def _generate_intermediate(
        self,
        input_ids: torch.Tensor,
        injected_kv_tuple: Optional[tuple] = None,
        max_new: Optional[int] = None,
        position_offset: int = 0,
        receiver_prompt_len: Optional[int] = None,
    ) -> tuple:
        """
        Generate up to max_new tokens for an intermediate agent.
        Returns the full KV tuple INCLUDING the generated tokens,
        so the next agent's context contains this agent's reasoning.
        """
        eos_ids = self._eos_ids
        if max_new is None:
            max_new = self.config.intermediate_max_new_tokens

        if injected_kv_tuple is not None:
            cache = self._to_dynamic_cache(injected_kv_tuple)
            cache_seq_len = injected_kv_tuple[0][0].shape[2]
            position_start = cache_seq_len + position_offset
            prompt_len = input_ids.shape[1]
            position_ids = torch.arange(
                position_start, position_start + prompt_len,
                device=self.device,
            ).unsqueeze(0)
            attention_mask = torch.ones(
                (1, cache_seq_len + prompt_len),
                dtype=torch.long, device=self.device,
            )
            with torch.no_grad():
                out = self.model(
                    input_ids=input_ids,
                    past_key_values=cache,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    use_cache=True,
                )
        else:
            with torch.no_grad():
                out = self.model(input_ids=input_ids, use_cache=True)
            position_start = 0
            prompt_len = input_ids.shape[1]

        running_cache = out.past_key_values
        next_logits = out.logits[:, -1, :]

        cur_pos = position_start + prompt_len
        for _ in range(max_new):
            next_token = self._sample_next_token(next_logits)
            tok_id = next_token.item()
            if tok_id in eos_ids:
                break
            with torch.no_grad():
                out = self.model(
                    input_ids=next_token,
                    past_key_values=running_cache,
                    position_ids=torch.tensor([[cur_pos]], device=self.device),
                    use_cache=True,
                )
            running_cache = out.past_key_values
            next_logits = out.logits[:, -1, :]
            cur_pos += 1

        return self._to_tuple(running_cache)

    def _generate_intermediate_with_hidden(
        self,
        input_ids: torch.Tensor,
        injected_kv_tuple: Optional[tuple] = None,
        max_new: Optional[int] = None,
        position_offset: int = 0,
        receiver_prompt_len: Optional[int] = None,
        hidden_positions: Optional[torch.Tensor] = None,
    ) -> tuple:
        """Like _generate_intermediate but also returns last hidden states for anchor embedding."""
        eos_ids = self._eos_ids
        if max_new is None:
            max_new = self.config.intermediate_max_new_tokens

        if max_new == 0:
            # Exp 3: the sender generates nothing. What it relays is its own prompt cache. Only a sender with nothing
            # injected can do this (agent 0); a later hop with a zero budget would need its cache folded in too.
            if injected_kv_tuple is not None:
                raise ValueError("max_new=0 is defined for a hop with no injected cache (the sender) only")
            with torch.no_grad():
                out = self.model(input_ids=input_ids, use_cache=True, output_hidden_states=True)
            self._last_generated_ids = []
            return self._to_tuple(out.past_key_values), out.hidden_states[-1], ""

        if injected_kv_tuple is None and not self._prime_without_cache():
            # Nothing to inject on this hop (always true for the Reasoner,
            # agent_idx 0) — there's no foreign-prompt cache_position mismatch
            # to work around here, so the manual per-token loop below buys
            # nothing. Let generate() do prefill+decode natively; measured
            # this session: this hop was paying the full manual-loop tax for
            # zero reason, since it was never actually injecting anything.
            # repetition_penalty comes from generation_kwargs (1.05 by
            # default, matching _sample_next_token's own penalty below) — see
            # PipelineConfig.generation_kwargs for why both paths now apply
            # the same penalty instead of both disabling it.
            with torch.no_grad():
                gen_out = self.model.generate(
                    input_ids=input_ids,
                    max_new_tokens=max_new,
                    use_cache=True,
                    return_dict_in_generate=True,
                    output_hidden_states=True,
                    **self.config.generation_kwargs,
                )
            # hidden_states[0] = the prompt-prefill step (one forward() call
            # over the whole prompt); [-1] = last layer. Same tensor this
            # branch produced before, just read off generate()'s own output
            # instead of a separate hand-rolled forward() call.
            last_hidden = gen_out.hidden_states[0][-1]  # (1, prompt_len, hidden)
            new_tokens = gen_out.sequences[0, input_ids.shape[1]:]
            generated_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
            self._last_generated_ids = new_tokens.tolist()
            return self._to_tuple(gen_out.past_key_values), last_hidden, generated_text

        # ── Real injection (Verifier/Finalizer hops): a manual "prime" step
        # is still unavoidable — generate()'s own first-call bookkeeping
        # (which tokens are "new" vs already in the cache) breaks when the
        # cache didn't come from the same prompt as input_ids (confirmed by
        # reading the installed transformers source: it computes
        # next_sequence_length = input_ids.shape[1] - past_key_values.get_
        # seq_length(), which goes negative here and produces garbage). So we
        # do that one forward() call ourselves, exactly as before. What
        # happens AFTER priming is handled below. A hop with no cache also
        # comes here when D1 asks for the same decoding as a cache hop. ────
        cache, cache_seq_len = self._cache_and_length(injected_kv_tuple)
        position_start = cache_seq_len + position_offset
        prompt_len = input_ids.shape[1]
        position_ids = torch.arange(
            position_start, position_start + prompt_len,
            device=self.device,
        ).unsqueeze(0)
        attention_mask = torch.ones(
            (1, cache_seq_len + prompt_len),
            dtype=torch.long, device=self.device,
        )
        gen_extra = {}
        if hidden_positions is not None:
            attention_mask, gen_extra = self._apply_hidden_mask(
                attention_mask, hidden_positions, cache_seq_len, position_offset)
        with torch.no_grad():
            out = self.model(
                input_ids=input_ids,
                past_key_values=cache,
                position_ids=position_ids,
                attention_mask=attention_mask,
                use_cache=True,
                output_hidden_states=True,
            )

        last_hidden = out.hidden_states[-1]  # (1, seq, hidden)
        running_cache = out.past_key_values
        next_logits = out.logits[:, -1, :]
        cur_pos = position_start + prompt_len

        if position_offset == 0 and not self._uses_nondefault_rope_scaling():
            # Once primed, running_cache's physical length already equals
            # the RoPE position the next token needs (no offset trick in
            # play) — generate() can take over for the rest of decode.
            #
            # Guarded the same way as _generate()'s matching branch: under
            # LongRoPE (Phi-3.5-mini), generate() can't reconstruct true
            # absolute position relative to original_max_position_embeddings
            # across an externally-primed cache. This method (used for the
            # Reasoner/Verifier hops, not just the Finalizer) has the exact
            # same fast path and was missed by the original fix — confirmed
            # via a real rerun (2026-09-10) that still produced 0.0%/0.0%
            # after _generate() alone was patched, because whichever hop's
            # cumulative sequence length first crosses
            # original_max_position_embeddings (4096) is the one that
            # breaks, and that's not always the Finalizer — it depends on
            # how long the accumulated context is by each hop.
            #
            # CORRECTION to the original version of this comment: omitting
            # attention_mask here does NOT avoid the crash — generate() auto-
            # builds its own default mask sized to match input_ids (length 1),
            # which makes attention_mask.shape[1] == input_ids.shape[1] (1==1)
            # true, wrongly telling _prefill() "input_ids is the FULL sequence,
            # slice it down to just the new part" -> next_sequence_length =
            # 1 - <real cache length> (deeply negative) -> input_ids sliced to
            # 0 elements -> crash deep in q_proj's reshape. Confirmed via an
            # actual run, not just reading the source.
            #
            # Fix: pass attention_mask explicitly, covering the FULL sequence
            # (cache so far + this 1 new token) — length cur_pos + 1, not 1.
            # That makes attention_mask.shape[1] != input_ids.shape[1], so the
            # "full sequence passed, please slice" branch never triggers, and
            # input_ids (just the 1 real new token) is used as-is, correctly.
            first_token = self._sample_next_token(next_logits)
            first_tok_id = first_token.item()
            if first_tok_id in eos_ids:
                generated_ids = []
            elif max_new <= 1:
                # Edge case (max_new is always 512 in practice, never hit):
                # still fold first_token into running_cache via one manual
                # forward, matching what the old per-token loop always did
                # even on its very last iteration — generate() isn't used
                # here since max_new_tokens=0 handling isn't worth depending
                # on for a case that doesn't occur with current configs.
                generated_ids = [first_tok_id]
                with torch.no_grad():
                    out = self.model(
                        input_ids=first_token,
                        past_key_values=running_cache,
                        position_ids=torch.tensor([[cur_pos]], device=self.device),
                        use_cache=True,
                    )
                running_cache = out.past_key_values
            else:
                handoff_mask = torch.ones((1, cur_pos + 1), dtype=torch.long, device=self.device)
                if hidden_positions is not None:
                    handoff_mask, gen_extra = self._apply_hidden_mask(
                        handoff_mask, hidden_positions, cache_seq_len, position_offset, full_len=cur_pos + 1)
                with torch.no_grad():
                    gen_out = self.model.generate(
                        input_ids=first_token,
                        past_key_values=running_cache,
                        attention_mask=handoff_mask,
                        max_new_tokens=max_new - 1,
                        use_cache=True,
                        return_dict_in_generate=True,
                        **gen_extra,
                        **self.config.generation_kwargs,
                    )
                generated_ids = gen_out.sequences[0].tolist()
                running_cache = gen_out.past_key_values
            generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            self._last_generated_ids = list(generated_ids)
            return self._to_tuple(running_cache), last_hidden, generated_text

        # ── position_offset != 0 (offset-corrected configs): keep the exact
        # manual loop — see the matching comment in _generate() above. ────
        generated_ids: List[int] = []
        for _ in range(max_new):
            next_token = self._sample_next_token(next_logits, generated_ids=generated_ids)
            tok_id = next_token.item()
            if tok_id in eos_ids:
                break
            generated_ids.append(tok_id)
            with torch.no_grad():
                out = self.model(
                    input_ids=next_token,
                    past_key_values=running_cache,
                    position_ids=torch.tensor([[cur_pos]], device=self.device),
                    use_cache=True,
                )
            running_cache = out.past_key_values
            next_logits = out.logits[:, -1, :]
            cur_pos += 1

        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        self._last_generated_ids = list(generated_ids)
        return self._to_tuple(running_cache), last_hidden, generated_text

    @staticmethod
    def _question_only(question: str) -> str:
        """Strip the "Context:\\n<passages>\\n\\n" block from a HotpotQA /
        2WikiMultihopQA question blob, keeping only "Question: <q>". Blobs
        without the "\\n\\nQuestion: " marker (e.g. GSM8K) are returned
        unchanged. Used only by the passage-access ablation."""
        marker = "\n\nQuestion: "
        idx = question.rfind(marker)
        if idx == -1:
            return question
        return question[idx + 2:]

    def _build_prompt(self, question: str, system_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.config.enable_thinking
        )
