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
from lakv.anchor_table import AnchorTable, question_key as make_key, compute_base_kv
from lakv.causal_audit import KVAuditPool, apply_causal_audit, PHASE1_AUDIT_MODES, DONOR_AUDIT_MODES
from lakv.span_mask import relay_span_mask
from lakv.confidence import ConfidenceStats, stats_from_logits
from lakv.cache_reliance import CacheReliance, attention_mass_on_prefix, mean_token_logprob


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


# ─── config / result dataclasses ──────────────────────────────────────────────

@dataclass
class PipelineConfig:
    use_layer_selection: bool       # True for Config C/D/E
    compression_mode: str           # 'none'|'uniform_int8'|'uniform_int4'|'adaptive'
    use_offset_correction: bool     # True for Config E only
    reconstruction_strategy: str    # 'zeros'|'nearest'|'interpolate'|'mask'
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
    # Phase 1 (2026-11-25) audit-mode parameters, see lakv/causal_audit.py.
    # real_zero_tail appends audit_pad_len zero K/V slots; real_pos_gap starts
    # the receiver audit_gap_len positions after the cache. Final hop only.
    audit_pad_len: int = 512
    audit_gap_len: int = 512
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
    # Cache-vs-own-knowledge check for the answering (last) agent -- see
    # lakv/cache_reliance.py. When True and a cache was injected at the last
    # hop, RunResult.cache_reliance records the no-cache counterfactual
    # answer, the teacher-forced log-prob of the produced answer with/without
    # the cache, and (if reliance_attention) attention mass on cache
    # positions. Costs roughly one extra generation + two scoring passes per
    # example. Off by default: every existing preset is unchanged.
    measure_cache_reliance: bool = False
    reliance_attention: bool = True
    # What "without the cache" means for measure_cache_reliance:
    #   "removed" (default, unchanged): the receiver runs with no cache at
    #     all, so its prompt starts at position 0 instead of cache_len.
    #   "masked": the cache stays in place but is masked in every layer
    #     (lakv/span_mask.py) -- the exact no-relay counterfactual at the
    #     SAME positions, which is what the relay gate compares against.
    reliance_counterfactual: str = "removed"
    # Final-hop decoding (relay gate, lakv/relay_gate.py). "standard" =
    # every existing preset. "dual" runs a relay stream and an off stream
    # (relay masked in every layer) in lockstep and decodes from
    # (1 - w) log p_off + w log p_relay, logging per-step divergence
    # features. relay_weight_schedule "fixed" uses relay_weight; "adacad"
    # uses w_t = 1 + JSD_t. plausibility_alpha applies only when w > 1.
    final_decode: str = "standard"
    relay_weight: float = 1.0
    relay_weight_schedule: str = "fixed"
    plausibility_alpha: float = 0.1
    _custom_layer_indices: Optional[List[int]] = None  # ablation: override tier selection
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

    def __post_init__(self):
        if self.system_prompts is None:
            self.system_prompts = list(PROMPT_SETS[self.dataset])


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
    cache_reliance: Optional[CacheReliance] = None  # only set when PipelineConfig.measure_cache_reliance
    dual_stream: Optional[dict] = None  # only set when PipelineConfig.final_decode == "dual"


# ─── pipeline ─────────────────────────────────────────────────────────────────

class LAKVPipeline:
    """Multi-agent KV-cache relay pipeline for Qwen2.5-7B."""

    def __init__(self, model, tokenizer, config: PipelineConfig, device: str = "cuda",
                 custom_layer_indices: Optional[List[int]] = None,
                 audit_pool: Optional["KVAuditPool"] = None,
                 record_audit_pool: Optional["KVAuditPool"] = None,
                 donor_schedule: Optional[Dict[str, str]] = None):
        """donor_schedule: {scored question key: donor question key} from
        causal_audit.build_donor_schedule. When given, donor modes use exactly
        that donor (same donor in every condition) instead of the legacy
        order-dependent rng draw. None = legacy behavior.

        audit_pool: a pre-built KVAuditPool to sample "mismatched" held-out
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
        self.N_LAYERS = model.config.num_hidden_layers
        self.audit_pool = audit_pool
        self.record_audit_pool = record_audit_pool
        self.donor_schedule = donor_schedule
        self._audit_rng = random.Random(getattr(config, "audit_donor_seed", 0))
        self.last_run_hop_logs: List[dict] = []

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

    @staticmethod
    def _hop_audit_mode(causal_audit_mode: str, is_last: bool) -> str:
        """Audit mode actually applied at this hop. Legacy modes act at every
        hop (unchanged). Phase 1 modes act at the final hop only: in this
        chain the final hop's substitution replaces the whole cumulative
        cache, so the answer depends only on it, and earlier zero tails would
        persist and compound."""
        if causal_audit_mode in PHASE1_AUDIT_MODES and not is_last:
            return "none"
        return causal_audit_mode

    @staticmethod
    def _injected_segments(real_segments: List[list], mode: str, real_len: int,
                           injected_len: int) -> List[list]:
        """Segments of the cache actually injected at this hop. Modes that keep
        the real cache keep its segments; real_zero_tail adds the zero block;
        any substitution is one opaque "substituted" segment."""
        if mode in ("none", "masked", "real_pos_gap", "real_manual_decode"):
            return [list(x) for x in real_segments]
        if mode == "real_zero_tail":
            return [list(x) for x in real_segments] + [["zero_tail", real_len, injected_len]]
        return [["substituted", 0, injected_len]]

    @staticmethod
    def _span_masked_layers(n_layers: int, selection_mask, strategy: str,
                            mask_all: bool) -> List[int]:
        """Layers whose relayed span is masked out of attention at this hop.

        mask_all ("masked" audit mode): every layer. reconstruction_strategy
        "mask" with layer selection: the layers that were dropped (their
        zero placeholders are then never attended). Otherwise none, which is
        every historical config."""
        if mask_all:
            return list(range(n_layers))
        if strategy == "mask" and selection_mask is not None:
            kept = set(selection_mask.kept_layer_indices)
            return [L for L in range(n_layers) if L not in kept]
        return []

    def _decode_path(self, injected: bool, position_offset: int, force_manual: bool, is_last: bool) -> str:
        """Which generation path a hop takes (logged; mirrors _generate and
        _generate_intermediate_with_hidden)."""
        if not injected:
            return "generate_no_cache"
        if not is_last:
            return "intermediate_injected"
        if position_offset == 0 and not force_manual and not self._uses_nondefault_rope_scaling():
            return "prime_then_generate"
        return "manual_loop"

    # ── public API ────────────────────────────────────────────────────────

    def run(self, question: str) -> RunResult:
        """Execute the 3-agent pipeline and return the final answer."""
        hop_stats: List[HopStat] = []
        hop_texts: List[str] = []
        kv_message: Optional[KVMessage] = None
        selection_mask: Optional[SelectionMask] = None
        pending_position_offset = 0
        total_bytes = 0
        answer = ""
        confidence: Optional[ConfidenceStats] = None
        cache_reliance: Optional[CacheReliance] = None
        dual_stream: Optional[dict] = None
        finalizer_latency = 0.0
        q_key = make_key(question)
        self.last_run_offset_logs = []
        self.last_run_audit_logs: List[dict] = []
        self.last_run_hop_logs = []
        # [(label, start, end)] key-slot segments of the cache the NEXT hop
        # receives (2026-11-25): which slots are each agent's prompt (for the
        # Reasoner: system prompt + passages + question) vs its generated
        # text. Enables segment-level masking analyses.
        relay_segments: List[list] = []

        # Compute base KV (no-prefix) once per question for anchor table updates
        base_kv: Optional[tuple] = None
        base_hidden: Optional[torch.Tensor] = None
        if self.anchor_table is not None:
            base_kv, base_hidden = compute_base_kv(
                self.model, self.tokenizer, question, self.device)

        n_agents = self.config.n_agents
        prompts = self.config.system_prompts

        for agent_idx in range(n_agents):
            system_prompt = prompts[agent_idx] if agent_idx < len(prompts) else prompts[-1]
            messages = [{"role": "system", "content": system_prompt}]
            if agent_idx == 0 and self.config.use_reasoner_few_shot and self.config.dataset == "gsm8k":
                for exemplar_q, exemplar_a in self.config.reasoner_few_shot_examples:
                    messages.append({"role": "user", "content": exemplar_q})
                    messages.append({"role": "assistant", "content": exemplar_a})
            if agent_idx >= 1 and not self.config.receiver_sees_passages:
                user_content = self._question_only(question)
            else:
                user_content = question
            messages.append({"role": "user", "content": user_content})
            prompt_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            input_ids = self.tokenizer(
                prompt_text, return_tensors="pt", add_special_tokens=False
            )["input_ids"].to(self.device)

            is_last = (agent_idx == n_agents - 1)

            # ── decompress + inject KV from previous agent ───────────
            injected_kv_tuple: Optional[tuple] = None
            hop_mode = self._hop_audit_mode(self.config.causal_audit_mode, is_last)
            layer_spans: Dict[int, tuple] = {}
            gen_offset = pending_position_offset
            force_manual = False
            hop_log = {"agent_idx": agent_idx, "mode": hop_mode,
                       "receiver_prompt_len": int(input_ids.shape[1]), "injected": False,
                       "real_len": None, "injected_len": 0}
            if self._should_inject_kv(kv_message, self.config.causal_audit_mode):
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
                    self.record_audit_pool.add(agent_idx, q_key, decompressed, question_text=question)

                hop_log["real_len"] = int(decompressed[0][0].shape[2])
                if hop_mode != "none":
                    donor_key = (self.donor_schedule.get(q_key)
                                 if self.donor_schedule is not None and hop_mode in DONOR_AUDIT_MODES
                                 else None)
                    if self.donor_schedule is not None and hop_mode in DONOR_AUDIT_MODES and donor_key is None:
                        raise KeyError("donor_schedule has no entry for this question")
                    decompressed, audit_log = apply_causal_audit(
                        mode=hop_mode,
                        real_kv=decompressed,
                        agent_idx=agent_idx,
                        question_key=q_key,
                        pool=self.audit_pool,
                        rng=self._audit_rng,
                        donor_key=donor_key,
                        pad_len=self.config.audit_pad_len,
                        gap_len=self.config.audit_gap_len,
                    )
                    audit_log["donor_assignment"] = "scheduled" if donor_key is not None else (
                        "legacy_rng" if hop_mode in DONOR_AUDIT_MODES else None)
                    self.last_run_audit_logs.append({"agent_idx": agent_idx, **audit_log})
                    gen_offset += int(audit_log.get("position_gap", 0))
                    force_manual = bool(audit_log.get("force_manual_decode", False))
                    hop_log.update({k: v for k, v in audit_log.items() if k != "donor_question"})
                    hop_log["mode"] = hop_mode

                injected_kv_tuple = decompressed
                hop_log["injected"] = True
                hop_log["injected_len"] = int(decompressed[0][0].shape[2])
                span_masked_layers = self._span_masked_layers(
                    n_layers=len(decompressed),
                    selection_mask=selection_mask if self.selector else None,
                    strategy=self.config.reconstruction_strategy,
                    mask_all=(hop_mode == "masked"))
                hop_log["relay_segments"] = self._injected_segments(
                    relay_segments, hop_mode, hop_log["real_len"], hop_log["injected_len"])
                if span_masked_layers:
                    span = (0, hop_log["injected_len"])
                    layer_spans = {L: span for L in span_masked_layers}
                    hop_log["span_masked_layers"] = list(span_masked_layers)
                    hop_log["span_mask"] = list(span)
            elif kv_message is not None:
                # causal_audit_mode == "dropped": a real upstream cache
                # exists at this hop but is deliberately never decompressed,
                # reconstructed, or substituted — injected_kv_tuple stays at
                # its default None above, exactly as if this hop had no
                # predecessor at all. Logged here, specifically outside the
                # branch above, since that branch is exactly what this
                # condition causes _should_inject_kv to skip.
                self.last_run_audit_logs.append({"agent_idx": agent_idx, "mode": "dropped"})
                hop_log["mode"] = "dropped"

            if agent_idx >= 1:
                hop_log["position_offset"] = int(gen_offset)
                hop_log["position_start"] = (hop_log["injected_len"] + int(gen_offset)
                                             if hop_log["injected"] else 0)
                hop_log["decode_path"] = self._decode_path(
                    hop_log["injected"], gen_offset, force_manual, is_last)
                self.last_run_hop_logs.append(hop_log)

            if is_last:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                _t0 = time.perf_counter()
                if self.config.final_decode == "dual" and injected_kv_tuple is not None:
                    answer, dual_stream = self._generate_dual_stream(
                        input_ids, injected_kv_tuple, layer_spans,
                        max_new_tokens=self.config.final_max_new_tokens,
                        position_offset=gen_offset,
                    )
                    hop_log["final_decode"] = "dual"
                else:
                    with relay_span_mask(self.model, layer_spans):
                        answer, confidence = self._generate(
                            input_ids,
                            injected_kv_tuple,
                            max_new_tokens=self.config.final_max_new_tokens,
                            position_offset=gen_offset,
                            receiver_prompt_len=input_ids.shape[1],
                            capture_confidence=self.config.capture_confidence,
                            force_manual_decode=force_manual,
                        )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                finalizer_latency = time.perf_counter() - _t0
                # Measured AFTER the latency timer so reliance bookkeeping
                # never inflates reported finalizer latency.
                # Not wrapped in relay_span_mask: the no-cache counterfactual
                # must not see the span mask (with no cache, span [0, inj)
                # would cover the receiver's OWN prompt). The method applies
                # layer_spans itself, to the with-cache passes only.
                if self.config.measure_cache_reliance and injected_kv_tuple is not None:
                    cache_reliance = self._measure_cache_reliance(
                        input_ids, injected_kv_tuple, answer,
                        position_offset=gen_offset, layer_spans=layer_spans,
                    )

            else:
                # Intermediate agent: generate reasoning, KV includes generated tokens
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                _t0 = time.perf_counter()
                with relay_span_mask(self.model, layer_spans):
                    raw_kv_tuple, agent_hidden, hop_text = self._generate_intermediate_with_hidden(
                        input_ids,
                        injected_kv_tuple,
                        max_new=self.config.intermediate_max_new_tokens,
                        position_offset=pending_position_offset,
                        receiver_prompt_len=input_ids.shape[1],
                    )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                hop_latency = time.perf_counter() - _t0
                hop_texts.append(hop_text)
                _inj = int(injected_kv_tuple[0][0].shape[2]) if injected_kv_tuple is not None else 0
                _P = int(input_ids.shape[1])
                _role = ("reasoner", "verifier", "finalizer")[agent_idx] if agent_idx < 3 else f"agent{agent_idx}"
                relay_segments = (list(hop_log.get("relay_segments") or []) if _inj else []) + [
                    [f"{_role}_prompt", _inj, _inj + _P],
                    [f"{_role}_gen", _inj + _P, int(raw_kv_tuple[0][0].shape[2])]]
                pending_position_offset = 0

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
            cache_reliance=cache_reliance,
            dual_stream=dual_stream,
        )

    def _prompt_len_for_agent(self, question: str, prompts: List[str], agent_idx: int) -> int:
        if agent_idx >= self.config.n_agents:
            return 0
        system_prompt = prompts[agent_idx] if agent_idx < len(prompts) else prompts[-1]
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        prompt_ids = self.tokenizer(
            prompt_text, return_tensors="pt", add_special_tokens=False
        )["input_ids"]
        return int(prompt_ids.shape[1])

    def _get_rope_theta(self) -> float:
        """Read rope_theta from model.config, handling the newer configs that
        nest it under a rope_parameters dict instead of exposing it directly."""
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
        """
        rp = getattr(self.model.config, 'rope_parameters', None)
        if rp is not None:
            return rp.get('rope_type', 'default') != 'default'
        rope_scaling = getattr(self.model.config, 'rope_scaling', None)
        return rope_scaling is not None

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

    def _generate(
        self,
        input_ids: torch.Tensor,
        injected_kv_tuple: Optional[tuple] = None,
        max_new_tokens: Optional[int] = None,
        position_offset: int = 0,
        receiver_prompt_len: Optional[int] = None,
        capture_confidence: bool = False,
        force_manual_decode: bool = False,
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

        if injected_kv_tuple is None:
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
            return self.tokenizer.decode(new_tokens, skip_special_tokens=True), confidence

        # ── KV injection: forward-prime then manual greedy decode ─────
        cache = self._to_dynamic_cache(injected_kv_tuple)
        cache_seq_len = injected_kv_tuple[0][0].shape[2]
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

        # force_manual_decode: Phase 1 real_manual_decode control, so a
        # real_pos_gap effect is not confused with the decode-path change.
        if position_offset == 0 and not force_manual_decode and not self._uses_nondefault_rope_scaling():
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
                with torch.no_grad():
                    gen_out = self.model.generate(
                        input_ids=first_token,
                        past_key_values=running_cache,
                        attention_mask=handoff_mask,
                        max_new_tokens=max_new_tokens - 1,
                        use_cache=True,
                        return_dict_in_generate=True,
                        output_scores=capture_confidence,
                        **self.config.generation_kwargs,
                    )
                generated_ids = gen_out.sequences[0].tolist()
                if capture_confidence:
                    confidence_logits.extend(gen_out.scores)
            confidence = stats_from_logits(confidence_logits) if capture_confidence else None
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
        return self.tokenizer.decode(generated, skip_special_tokens=True), confidence

    def _measure_cache_reliance(
        self,
        input_ids: torch.Tensor,
        injected_kv_tuple: tuple,
        answer: str,
        position_offset: int = 0,
        layer_spans: Optional[Dict[int, object]] = None,
    ) -> CacheReliance:
        """Did the last agent use the relayed cache or its own knowledge?
        See lakv/cache_reliance.py for what each field can and cannot show.

        Positions mirror _generate exactly: the receiver prompt starts at
        cache_len + position_offset and the answer continues right after it.

        layer_spans: the span mask the real decode ran under (C_mask/D_mask,
        masked audit). Applied to the WITH-cache passes only. The
        counterfactual is chosen by config.reliance_counterfactual:
        "removed" runs with no cache (positions from 0) and no span mask;
        "masked" keeps the cache but masks it in every layer (same positions).
        """
        cache_len = injected_kv_tuple[0][0].shape[2]
        prompt_len = input_ids.shape[1]
        cf = self.config.reliance_counterfactual
        if cf not in ("removed", "masked"):
            raise ValueError(f"reliance_counterfactual must be 'removed' or 'masked', got {cf!r}")
        all_spans = {L: (0, cache_len) for L in range(len(injected_kv_tuple))}

        # (1) Counterfactual answer: same receiver, same prompt, no relay.
        if cf == "removed":
            answer_no_cache, _ = self._generate(
                input_ids, None, max_new_tokens=self.config.final_max_new_tokens)
        else:
            with relay_span_mask(self.model, all_spans):
                answer_no_cache, _ = self._generate(
                    input_ids, injected_kv_tuple,
                    max_new_tokens=self.config.final_max_new_tokens,
                    position_offset=position_offset,
                    receiver_prompt_len=prompt_len)
        rel = CacheReliance(answer_no_cache=answer_no_cache,
                            cache_len=cache_len, prompt_len=prompt_len)

        ans_ids = self.tokenizer(answer, return_tensors="pt",
                                 add_special_tokens=False)["input_ids"].to(self.device)
        n_ans = ans_ids.shape[1]
        rel.n_answer_tokens = n_ans
        if n_ans == 0:
            return rel
        targets = ans_ids[0]

        # (2a) Teacher-forced log-prob of the produced answer WITHOUT the relay.
        if cf == "removed":
            with torch.no_grad():
                out = self.model(input_ids=torch.cat([input_ids, ans_ids], dim=1), use_cache=False)
            logits_wo = out.logits[0, prompt_len - 1: prompt_len - 1 + n_ans]
        else:
            logits_wo, _ = self._teacher_forced_with_cache(
                input_ids, injected_kv_tuple, ans_ids, position_offset, all_spans, want_attn=False)
        rel.logprob_without_cache = mean_token_logprob(logits_wo, targets)

        # (2b) ... and WITH the relay, under the real decode's span mask.
        logits_w, attns = self._teacher_forced_with_cache(
            input_ids, injected_kv_tuple, ans_ids, position_offset, layer_spans,
            want_attn=bool(self.config.reliance_attention))
        rel.logprob_with_cache = mean_token_logprob(logits_w, targets)
        rel.logprob_gain = rel.logprob_with_cache - rel.logprob_without_cache
        if attns:
            rel.attn_mass_on_cache, rel.attn_mass_per_layer = attention_mass_on_prefix(attns, cache_len)
        return rel

    def _teacher_forced_with_cache(
        self,
        input_ids: torch.Tensor,
        injected_kv_tuple: tuple,
        ans_ids: torch.Tensor,
        position_offset: int,
        layer_spans: Optional[Dict[int, object]],
        want_attn: bool,
    ):
        """Logits predicting each answer token (rows aligned to ans_ids[0]),
        with the injected cache in place and layer_spans masked. Primes over
        the prompt (sdpa, no attentions: cache_len x prompt_len per head per
        layer would be large), then scores the answer tokens in a second pass,
        the only place attention rows are needed. Returns (logits [n_ans, V],
        list of attention tensors, possibly empty)."""
        cache_len = injected_kv_tuple[0][0].shape[2]
        prompt_len = input_ids.shape[1]
        n_ans = ans_ids.shape[1]
        position_start = cache_len + position_offset
        with relay_span_mask(self.model, layer_spans):
            with torch.no_grad():
                out1 = self.model(
                    input_ids=input_ids,
                    past_key_values=self._to_dynamic_cache(injected_kv_tuple),
                    position_ids=torch.arange(position_start, position_start + prompt_len,
                                              device=self.device).unsqueeze(0),
                    attention_mask=torch.ones((1, cache_len + prompt_len),
                                              dtype=torch.long, device=self.device),
                    use_cache=True,
                )
            logit_rows = [out1.logits[0, -1:]]  # predicts ans_ids[0, 0]

            prev_impl = getattr(self.model.config, "_attn_implementation", None)
            switched = False
            if want_attn and prev_impl != "eager":
                try:
                    self.model.set_attn_implementation("eager")
                    switched = True
                except Exception:
                    want_attn = False  # backend can't return attentions; skip, don't fail the run
            ans_start = position_start + prompt_len
            try:
                with torch.no_grad():
                    out2 = self.model(
                        input_ids=ans_ids,
                        past_key_values=out1.past_key_values,
                        position_ids=torch.arange(ans_start, ans_start + n_ans,
                                                  device=self.device).unsqueeze(0),
                        attention_mask=torch.ones((1, cache_len + prompt_len + n_ans),
                                                  dtype=torch.long, device=self.device),
                        use_cache=True,
                        output_attentions=want_attn,
                    )
            finally:
                if switched:
                    self.model.set_attn_implementation(prev_impl)
        if n_ans > 1:
            logit_rows.append(out2.logits[0, :n_ans - 1])
        attns = []
        if want_attn:
            attns = [a for a in (getattr(out2, "attentions", None) or []) if a is not None]
        return torch.cat(logit_rows, dim=0), attns

    def _generate_dual_stream(
        self,
        input_ids: torch.Tensor,
        injected_kv_tuple: tuple,
        layer_spans: Optional[Dict[int, object]],
        max_new_tokens: Optional[int] = None,
        position_offset: int = 0,
    ) -> Tuple[str, dict]:
        """Final-hop decode from two streams in lockstep (lakv/relay_gate.py).

        Relay stream: the injected cache under the config's own span mask
        (layer_spans; empty for A). Off stream: the same cache masked in
        EVERY layer, the exact no-relay counterfactual at the same positions.
        Each step combines (1 - w) log p_off + w log p_relay after applying
        the repetition penalty to each stream's raw logits, so w == 1
        reproduces ordinary relay decoding token for token and w == 0
        reproduces the all-layers-masked decode. Greedy only.

        Returns (answer, info): schedule, weights, aggregated step features
        and token count.
        """
        from lakv.relay_gate import (step_features, combine_logprobs,
                                     adacad_weight, aggregate_step_features)
        if position_offset != 0:
            raise ValueError("dual-stream decode does not support position_offset != 0 (E configs)")
        if self.config.generation_kwargs.get("do_sample", False):
            raise ValueError("dual-stream decode is greedy only")
        schedule = self.config.relay_weight_schedule
        if schedule not in ("fixed", "adacad"):
            raise ValueError(f"relay_weight_schedule must be 'fixed' or 'adacad', got {schedule!r}")
        if max_new_tokens is None:
            max_new_tokens = self.config.final_max_new_tokens
        eos_ids = self._eos_ids
        cache_len = injected_kv_tuple[0][0].shape[2]
        prompt_len = input_ids.shape[1]
        all_spans = {L: (0, cache_len) for L in range(len(injected_kv_tuple))}
        relay_spans = dict(layer_spans or {})
        pos = cache_len + position_offset

        def prime(spans):
            with relay_span_mask(self.model, spans), torch.no_grad():
                out = self.model(
                    input_ids=input_ids,
                    past_key_values=self._to_dynamic_cache(injected_kv_tuple),
                    position_ids=torch.arange(pos, pos + prompt_len, device=self.device).unsqueeze(0),
                    attention_mask=torch.ones((1, cache_len + prompt_len), dtype=torch.long, device=self.device),
                    use_cache=True,
                )
            return out.past_key_values, out.logits[:, -1, :]

        def advance(cache, spans, tok, cur):
            with relay_span_mask(self.model, spans), torch.no_grad():
                out = self.model(
                    input_ids=tok, past_key_values=cache,
                    position_ids=torch.tensor([[cur]], device=self.device),
                    attention_mask=torch.ones((1, cur + 1), dtype=torch.long, device=self.device),
                    use_cache=True,
                )
            return out.past_key_values, out.logits[:, -1, :]

        rep = float(self.config.generation_kwargs.get("repetition_penalty", 1.0))

        def penalise(logits, generated):
            if rep == 1.0 or not generated:
                return logits
            ids = torch.tensor(sorted(set(generated)), device=logits.device, dtype=torch.long)
            seen = logits[0, ids]
            logits = logits.clone()
            logits[0, ids] = torch.where(seen < 0, seen * rep, seen / rep)
            return logits

        cache_r, logits_r = prime(relay_spans)
        cache_m, logits_m = prime(all_spans)
        cur = pos + prompt_len
        generated: List[int] = []
        feats: List[dict] = []
        weights: List[float] = []
        for _ in range(max_new_tokens):
            lr = penalise(logits_r, generated)
            lm = penalise(logits_m, generated)
            f = step_features(lr[0], lm[0])
            w = adacad_weight(f["jsd"]) if schedule == "adacad" else float(self.config.relay_weight)
            tok_id = int(combine_logprobs(lr, lm, w, self.config.plausibility_alpha).argmax(-1).item())
            if tok_id in eos_ids:
                break
            feats.append(f)
            weights.append(w)
            generated.append(tok_id)
            tok = torch.tensor([[tok_id]], device=self.device)
            cache_r, logits_r = advance(cache_r, relay_spans, tok, cur)
            cache_m, logits_m = advance(cache_m, all_spans, tok, cur)
            cur += 1

        info = {
            "schedule": schedule,
            "relay_weight": float(self.config.relay_weight) if schedule == "fixed" else None,
            "plausibility_alpha": float(self.config.plausibility_alpha),
            "mean_weight": float(sum(weights) / len(weights)) if weights else None,
            "n_tokens": len(generated),
            "features": aggregate_step_features(feats),
        }
        return self.tokenizer.decode(generated, skip_special_tokens=True), info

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
    ) -> tuple:
        """Like _generate_intermediate but also returns last hidden states for anchor embedding."""
        eos_ids = self._eos_ids
        if max_new is None:
            max_new = self.config.intermediate_max_new_tokens

        if injected_kv_tuple is None:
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
            return self._to_tuple(gen_out.past_key_values), last_hidden, generated_text

        # ── Real injection (Verifier/Finalizer hops): a manual "prime" step
        # is still unavoidable — generate()'s own first-call bookkeeping
        # (which tokens are "new" vs already in the cache) breaks when the
        # cache didn't come from the same prompt as input_ids (confirmed by
        # reading the installed transformers source: it computes
        # next_sequence_length = input_ids.shape[1] - past_key_values.get_
        # seq_length(), which goes negative here and produces garbage). So we
        # do that one forward() call ourselves, exactly as before. What
        # happens AFTER priming is handled below. ─────────────────────────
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
                with torch.no_grad():
                    gen_out = self.model.generate(
                        input_ids=first_token,
                        past_key_values=running_cache,
                        attention_mask=handoff_mask,
                        max_new_tokens=max_new - 1,
                        use_cache=True,
                        return_dict_in_generate=True,
                        **self.config.generation_kwargs,
                    )
                generated_ids = gen_out.sequences[0].tolist()
                running_cache = gen_out.past_key_values
            generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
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
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
