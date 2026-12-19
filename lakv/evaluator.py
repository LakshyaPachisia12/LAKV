"""
LAKV Module 6: Evaluator

Runs all pipeline configurations on a dataset, collects per-sample metrics,
and produces the results table suitable for a paper.
"""

import csv
import copy
import json
import random as _random_for_ablation
import shutil
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import torch
from tqdm import tqdm

from lakv.pipeline import LAKVPipeline, PipelineConfig, PROMPT_SETS, RunResult, neutral_prompt_set
from lakv.qa_scoring import extract_qa_answer, exact_match_score, f1_score
from lakv.causal_audit import (KVAuditPool, DiskKVAuditPool, DonorUnavailable, DONOR_SOURCE_MODES)
from lakv.cache_corruption import (CONFIG_SUFFIX_RE, is_corruption_mode, split_maskzero,
                                   uses_length_matched_donor)
from lakv.necessity_curve import HideSpec, make_receiver_question, split_hide_suffix
from lakv.anchor_table import question_key as make_question_key
from lakv.mmlu_pro import extract_option_letter
from lakv.b1 import (DonorRecordStore, RecordedDonorSource, check_b1_order, first_unavailable,
                     split_text_stream)
from lakv.d9_report import d9_report, format_cell
from lakv.filler import FILLER_MODES, FILLER_SUFFIXES, check_filler_order, filler_real_config, real_arm_cache_lengths
from lakv.pool_cleanup import delete_pool_directory
from lakv.pool_fingerprint import (PoolFingerprintError, build_fingerprint, check_pool_fingerprint,
                                   differs_only_in_donor_count, fingerprint_differences, read_fingerprint,
                                   write_fingerprint)
from lakv.protocol import ProtocolSwitches, describe_switches
from lakv.skipped import skipped_questions_report


TWO_AGENT_BENCH_PROMPTS = {
    "gsm8k": [
        (
            "You are a careful mathematical reasoning agent.\n"
            "Solve step-by-step internally.\n"
            "Be accurate."
        ),
        (
            "You have access to previous reasoning memory.\n"
            "Use it to solve the problem.\n\n"
            "Return ONLY:\n\n"
            "#### number"
        ),
    ],
    "hotpotqa": [
        (
            "You are a careful reading-comprehension agent.\n"
            "Read the given context passages and answer the question "
            "internally.\n"
            "Be accurate and use only the given context."
        ),
        (
            "You have access to previous reasoning memory.\n"
            "Use it to answer the question.\n\n"
            "Return ONLY:\n\n"
            "The answer is: <short answer>"
        ),
    ],
}
# Same reasoning as PROMPT_SETS["2wikimultihopqa"] in pipeline.py — identical
# context+question shape as HotpotQA, so the two_agent bench prompts apply
# unchanged. Only exercised when --arch two_agent is passed.
TWO_AGENT_BENCH_PROMPTS["2wikimultihopqa"] = TWO_AGENT_BENCH_PROMPTS["hotpotqa"]
TWO_AGENT_BENCH_PROMPTS["musique"] = TWO_AGENT_BENCH_PROMPTS["hotpotqa"]


# ── config presets ────────────────────────────────────────────────────────────

PRESETS: Dict[str, Optional[PipelineConfig]] = {
    # single_agent is not a PipelineConfig preset — it uses a different
    # pipeline class (SingleAgentPipeline / SingleAgentPipelineConfig from
    # lakv_v2.pipeline.single_agent) with no relay, compression, or layer
    # selection at all. It's listed here (value=None) purely so it shows up
    # in PRESETS for discoverability/enumeration; _build_pipeline() special-
    # cases cfg_name == "single_agent" BEFORE ever indexing into PRESETS, so
    # this entry is never deepcopy'd or passed through _apply_arch(). Do not
    # replace None with a real PipelineConfig — SingleAgentPipelineConfig has
    # an incompatible shape (no n_agents/system_prompts/etc.) and would break
    # here if the special-case above it were ever removed.
    "single_agent": None,
    # text_agent: same 3-agent role structure/prompts as Config A, but agents
    # communicate via literal decoded text instead of KV injection - see
    # lakv_v2.pipeline.text_agent.TextAgentPipeline. Also not a PipelineConfig;
    # _build_pipeline special-cases it the same way as single_agent above.
    "text_agent": None,
    # *_matched: same pipelines as single_agent/text_agent, but capped at
    # final_max_new_tokens=512 to match every KV-relay config's final-hop
    # budget instead of the 1536 single_agent/text_agent use by default (see
    # PipelineConfig.final_max_new_tokens for why 512 isn't raised — a real
    # OOM constraint on this GPU, not an arbitrary choice). Use these for the
    # primary apples-to-apples comparison; single_agent/text_agent (1536)
    # remain available as a secondary, unconstrained-ceiling reference.
    "single_agent_matched": None,
    "text_agent_matched": None,
    "A": PipelineConfig(
        use_layer_selection=False, compression_mode="none",
        use_offset_correction=False, reconstruction_strategy="zeros",
    ),
    "B_int8": PipelineConfig(
        use_layer_selection=False, compression_mode="uniform_int8",
        use_offset_correction=False, reconstruction_strategy="zeros",
    ),
    "B_int4": PipelineConfig(
        use_layer_selection=False, compression_mode="uniform_int4",
        use_offset_correction=False, reconstruction_strategy="zeros",
        outlier_clipping=True,
    ),
    # Phase 3 of the research-extensions plan: identical to B_int4 in every
    # setting (outlier_clipping stays on, so this is a clean single-variable
    # comparison) except the quantization scheme itself — rotates each head's
    # K/V by a fixed Hadamard matrix before quantizing (TurboQuant/PolarQuant-
    # inspired, see lakv/kv_compressor.py's rotation section for exactly what
    # is and isn't a faithful reproduction of that paper). Tests whether
    # B_int4's total collapse (CLAUDE.md: 0.0%/0.0%) is a quantization-scheme
    # artifact or a real 4-bit ceiling for this model.
    "B_int4_turboquant": PipelineConfig(
        use_layer_selection=False, compression_mode="uniform_int4_rotated",
        use_offset_correction=False, reconstruction_strategy="zeros",
        outlier_clipping=True,
    ),
    # Diagnostic pair, not a "real" config to report (same convention as
    # E_strict/E_nodelta above) — B_int4_turboquant produced wildly out-of-
    # distribution decoded tokens on a real n=100 HotpotQA run (literal Java
    # class names, random CJK characters), a failure SHAPE inconsistent with
    # ordinary quantization noise. Leading hypothesis: rotating K interacts
    # badly with RoPE, which is already applied to K before it's cached (V
    # has no RoPE). This isolates that: only V is rotated, K goes through
    # the exact same code path as plain B_int4 (verified bit-identical by
    # tests/test_kv_compressor_rotation.py). If this config's failure mode
    # looks like B_int4's ordinary degradation instead of turboquant's
    # bizarre one, that confirms the RoPE-interaction hypothesis.
    "B_int4_turboquant_vonly": PipelineConfig(
        use_layer_selection=False, compression_mode="uniform_int4_rotated_v_only",
        use_offset_correction=False, reconstruction_strategy="zeros",
        outlier_clipping=True,
    ),
    # KIVI-inspired (Liu et al., ICML'24) alternative to the rotation
    # approach above: instead of rotating K (which produced bizarre
    # out-of-distribution tokens, plausibly from disrupting K's RoPE
    # encoding), quantize K per-channel instead of per-head. V is unchanged
    # from plain B_int4 (not implicated in the RoPE-interaction failure).
    # See lakv/kv_compressor.py's _quantize_per_channel docstring for the
    # full reasoning and what's simplified relative to the original paper.
    "B_int4_kivi": PipelineConfig(
        use_layer_selection=False, compression_mode="uniform_int4_kivi_k_channel",
        use_offset_correction=False, reconstruction_strategy="zeros",
        outlier_clipping=True,
    ),
    # Recombination of the two validated pieces above, not new untested
    # math: K uses KIVI's per-channel grouping (uniform_int4_kivi_k_channel),
    # V uses the Hadamard rotation (uniform_int4_rotated_v_only). Built to
    # test whether V benefits from rotation ON TOP OF K's RoPE-safe fix, or
    # whether that's unnecessary complexity once K alone is fixed — compare
    # against B_int4_kivi specifically, don't assume this wins by default.
    "B_int4_hybrid": PipelineConfig(
        use_layer_selection=False, compression_mode="uniform_int4_hybrid",
        use_offset_correction=False, reconstruction_strategy="zeros",
        outlier_clipping=True,
    ),
    # KIVI's OTHER asymmetric half, not yet tried: real KIVI quantizes K
    # per-channel AND V per-token (not per-head for either) — every config
    # above left V on the original per-head path. Per-token gives each
    # sequence position its own quant range, motivated by V's real variation
    # (unlike K's) living across positions rather than channels — some
    # tokens' content simply matters more than others. Compare against
    # B_int4_kivi to see whether V's own axis fix adds anything on top of
    # K's, the same "let the data decide" discipline as B_int4_hybrid.
    "B_int4_kivi_full": PipelineConfig(
        use_layer_selection=False, compression_mode="uniform_int4_kivi_full",
        use_offset_correction=False, reconstruction_strategy="zeros",
        outlier_clipping=True,
    ),
    "C": PipelineConfig(
        use_layer_selection=True, compression_mode="none",
        use_offset_correction=False, reconstruction_strategy="zeros",
    ),
    "C_nearest": PipelineConfig(
        use_layer_selection=True, compression_mode="none",
        use_offset_correction=False, reconstruction_strategy="nearest",
    ),
    "C_interpolate": PipelineConfig(
        use_layer_selection=True, compression_mode="none",
        use_offset_correction=False, reconstruction_strategy="interpolate",
    ),
    "D": PipelineConfig(
        use_layer_selection=True, compression_mode="adaptive",
        use_offset_correction=False, reconstruction_strategy="zeros",
        outlier_clipping=True,
    ),
    "D_nearest": PipelineConfig(
        use_layer_selection=True, compression_mode="adaptive",
        use_offset_correction=False, reconstruction_strategy="nearest",
        outlier_clipping=True,
    ),
    "D_interpolate": PipelineConfig(
        use_layer_selection=True, compression_mode="adaptive",
        use_offset_correction=False, reconstruction_strategy="interpolate",
        outlier_clipping=True,
    ),
    "E": PipelineConfig(
        use_layer_selection=True, compression_mode="adaptive",
        use_offset_correction=True, reconstruction_strategy="zeros",
        outlier_clipping=True,
    ),
    "E_int8": PipelineConfig(
        use_layer_selection=True, compression_mode="uniform_int8",
        use_offset_correction=True, reconstruction_strategy="zeros",
    ),
    # Diagnostic pair, not a "real" config to report — isolates whether E's
    # accuracy gap vs A is caused by low-confidence anchor corrections being
    # applied anyway (graceful_degradation=True, the default) rather than
    # rejected in favor of uncorrected relay. Identical to E/E_int8 in every
    # other respect. See PipelineConfig.anchor_graceful_degradation.
    "E_strict": PipelineConfig(
        use_layer_selection=True, compression_mode="adaptive",
        use_offset_correction=True, reconstruction_strategy="zeros",
        outlier_clipping=True, anchor_graceful_degradation=False,
    ),
    "E_int8_strict": PipelineConfig(
        use_layer_selection=True, compression_mode="uniform_int8",
        use_offset_correction=True, reconstruction_strategy="zeros",
        anchor_graceful_degradation=False,
    ),
    # No longer just a diagnostic — after fixing query_correction to apply
    # the delta on top of the REAL relayed KV (matching the actual KVCOMM
    # reference design) instead of a substitute reconstruction, this is now
    # a legitimate config in its own right: D's real content, plus a pure
    # RoPE position-shift, with the anchor-transferred delta switched off.
    # Useful to isolate delta's own contribution once E's baseline (delta on)
    # is trustworthy. See PipelineConfig.anchor_delta_scale.
    "E_nodelta": PipelineConfig(
        use_layer_selection=True, compression_mode="adaptive",
        use_offset_correction=True, reconstruction_strategy="zeros",
        outlier_clipping=True, anchor_delta_scale=0.0,
    ),
}


# ── causal-audit configs (Phase 1 of the research-extensions plan) ────────────
# Not separate PRESETS entries (the brief explicitly calls for parametrized
# plumbing, not nine near-duplicate pipelines) — instead, a name suffix on an
# existing base config dispatches to the same preset with causal_audit_mode
# set. "mismatched" additionally requires a pre-built KVAuditPool — see
# Evaluator._build_audit_pool and the pre-pass in run_experiment.
AUDIT_BASE_CONFIGS = ("A", "D", "B_int8")
AUDIT_MODE_SUFFIXES = {
    "_audit_zeroed": "zeroed",
    "_audit_random": "random",
    "_audit_mismatched": "mismatched",
    "_audit_dropped": "dropped",
    # Matched-donor modes (docs/matched_donor_design.md; UNTESTED ON GPU).
    "_audit_length_matched": "length_matched",
    "_audit_matched_passages": "matched_passages",
    "_audit_matched_wrong_answer": "matched_wrong_answer",
    "_audit_self_replay": "self_replay",
    # D2 (--fix_d2): a cache of neutral filler tokens as long as the real arm's cache. See lakv/filler.py.
    **FILLER_SUFFIXES,
}
AUDIT_MISMATCHED_POOL_SIZE = 20
# length_matched needs many donors so a within-5% length match usually exists
# (about 94% per hop at 100 donors vs 82% at 20; see the design doc).
AUDIT_LENGTH_MATCHED_POOL_SIZE = 100
# The matched-donor modes are implemented for the uncompressed chain only.
AUDIT_NEW_MODE_BASES = ("A",)


def valid_audit_config_names() -> List[str]:
    """Every audit config name the matched-donor work adds (A and A_nopass)."""
    names = []
    for base in ("A", "A_nopass"):
        for suffix in ("_audit_length_matched", "_audit_matched_passages",
                       "_audit_matched_wrong_answer", "_audit_self_replay"):
            names.append(base + suffix)
    return names


def parse_audit_config_name(cfg_name: str):
    """Split a config name into (preset_name, pool_key, audit_mode, nopass).

    "<base>[_nopass][_audit_<mode>]", e.g. "A", "A_audit_dropped",
    "A_nopass", "A_nopass_audit_mismatched", "text_agent_audit_mismatched".
    pool_key is the name BEFORE the "_nopass" strip (so a no-passage chain
    gets its own mismatched pool, recorded from a no-passage chain);
    preset_name is the underlying preset ("A", "text_agent", ...).
    """
    cfg_name, _maskzero = split_maskzero(cfg_name)  # opt-in "_maskzero" suffix: handled in _build_pipeline
    base_name, audit_mode = cfg_name, "none"
    corr = CONFIG_SUFFIX_RE.search(cfg_name)  # dose-response corruption: _audit_real_pad25, _audit_lm_trunc50, ...
    if corr:
        base_name, audit_mode = cfg_name[: corr.start()], corr.group(1)
    else:
        for suffix, mode in AUDIT_MODE_SUFFIXES.items():
            if cfg_name.endswith(suffix):
                base_name, audit_mode = cfg_name[: -len(suffix)], mode
                break
    pool_key = base_name
    nopass = False
    if base_name.endswith("_nopass"):
        base_name = base_name[: -len("_nopass")]
        nopass = True
    return base_name, pool_key, audit_mode, nopass


def validate_hide_config(core_name: str, hide: HideSpec, original: str) -> None:
    """The relay-necessity curve (UNTESTED ON GPU) is defined for the uncompressed chain `A` with the real or dropped
    arm (design: docs/necessity_curve_design.md, section 5). The gold axis also has the length-matched wrong arm. Its
    donor chains hide passages the same way (see donor_pool_key)."""
    base, _pool, audit_mode, nopass = parse_audit_config_name(core_name)
    if base != "A" or nopass:
        raise ValueError(f"{original!r}: hide suffixes are supported on base config 'A' only (got {base!r})")
    if audit_mode == "length_matched" and hide.axis == "gold":
        return
    if audit_mode not in ("none", "dropped"):
        raise ValueError(f"{original!r}: hide suffixes support only the real arm and _audit_dropped, and on the gold "
                         f"axis _audit_length_matched (got audit mode {audit_mode!r})")


def donor_pool_key(cfg_name: str) -> str:
    """The pool key of a config. It keeps a hide suffix, so each hide level has its own donors: in an
    A_hidegold1 pool, the donors' receivers also had one gold passage hidden, like the scored receivers."""
    core_name, hide = split_hide_suffix(cfg_name, AUDIT_MODE_SUFFIXES)
    pool_key = parse_audit_config_name(core_name)[1]
    return pool_key if hide is None else pool_key + hide.suffix


# ── ablation presets (require custom layer indices, built at runtime) ─────────
# These are registered by name; Evaluator builds them after loading the profile.
ABLATION_CONFIGS = {
    "C_random_20_s0": {"type": "random_select", "n_keep": 20, "seed": 0},
    "C_random_20_s1": {"type": "random_select", "n_keep": 20, "seed": 1},
    "C_random_20_s2": {"type": "random_select", "n_keep": 20, "seed": 2},
    # fixed_select: keep the first / last n_keep layers. On the original
    # 28-layer model these are exactly range(20) and range(8, 28).
    "C_top20":        {"type": "fixed_select",  "n_keep": 20, "side": "first"},
    "C_bottom20":     {"type": "fixed_select",  "n_keep": 20, "side": "last"},
}


# Layer-band ablation (kept separate from ABLATION_CONFIGS so the legacy 20-layer presets and the tests
# that iterate them are untouched). Relay only one contiguous third of the layers (the rest are rebuilt
# as zeros, as in C/D), hidden setting (the receivers do not see the passages). Third boundaries:
# round(n/3), round(2n/3); on the 28-layer Qwen2.5 that is layers 0-8 / 9-18 / 19-27.
LAYER_BAND_CONFIGS = {
    "A_nopass_layers_first3": {"type": "third", "which": 0, "receiver_sees_passages": False},
    "A_nopass_layers_mid3":   {"type": "third", "which": 1, "receiver_sees_passages": False},
    "A_nopass_layers_last3":  {"type": "third", "which": 2, "receiver_sees_passages": False},
}

# Region-ablation arms (hidden setting): relay the whole chain cache but hide one region from
# attention via the existing hidden-position mask. "mask" = the region that is HIDDEN.
# passage_region_only hides the reasoning (generated) tokens; reasoning_region_only hides the
# passage tokens. Separate from ABLATION_CONFIGS so those keep their meaning.
REGION_CONFIGS = {
    "A_nopass_region_passages_only": {"base": "A_nopass", "mask": "reasoning"},
    "A_nopass_region_reasoning_only": {"base": "A_nopass", "mask": "passages"},
}


def resolve_ablation_indices(spec: dict, n_layers: int) -> List[int]:
    """Kept-layer indices for an ABLATION_CONFIGS spec on an n_layers model.

    n_layers must come from the loaded model's config (28 Qwen2.5-7B,
    32 Mistral-7B, 36 Qwen3-8B), never a literal. n_keep is an absolute
    layer count, unchanged from the original 28-layer definition.
    """
    if spec["type"] == "third":
        if n_layers < 3:
            raise ValueError(f"cannot split a {n_layers}-layer model into thirds")
        bounds = [0, round(n_layers / 3), round(2 * n_layers / 3), n_layers]
        which = spec["which"]
        if which not in (0, 1, 2):
            raise ValueError(f"unknown third {which!r}")
        return list(range(bounds[which], bounds[which + 1]))
    n_keep = spec["n_keep"]
    if not 0 < n_keep <= n_layers:
        raise ValueError(f"n_keep={n_keep} invalid for a {n_layers}-layer model")
    if spec["type"] == "random_select":
        rng = _random_for_ablation.Random(spec["seed"])
        return sorted(rng.sample(range(n_layers), n_keep))
    if spec["type"] == "fixed_select":
        if spec["side"] == "first":
            return list(range(n_keep))
        if spec["side"] == "last":
            return list(range(n_layers - n_keep, n_layers))
        raise ValueError(f"unknown side {spec['side']!r}")
    raise ValueError(f"unknown ablation type {spec['type']!r}")


def extract_answer(text: str) -> Optional[str]:
    """Extract numeric answer, preferring explicit final-answer markers with robust fallbacks.

    Priority order: #### N  >  \\boxed{N}  >  "answer is/=/: N"  >  a bare-number
    line  >  last number in the text. The first three patterns anchor on an
    explicit "this is the final answer" marker, so they are checked (in that
    order) BEFORE any digit-repair cleanup runs — this prevents unrelated
    numbers elsewhere in the reasoning from ever outranking a clearly marked
    final answer.
    """
    if not text:
        return None

    # Repair split-digit corruption like "1!2!0" -> "120": only merge digits
    # separated by punctuation/symbols with NO whitespace and NO letters in
    # between. This intentionally does NOT merge two distinct numbers that
    # appear in ordinary prose (e.g. "4 apples and 7 oranges"), since that gap
    # contains letters/spaces and won't match — merging those was the bug that
    # turned "\boxed{7}" plus an earlier "4" into a spurious "47".
    cleaned = re.sub(r"(?<=\d)[^\w\s.,\-]+(?=\d)", "", text)

    for candidate in (text, cleaned):
        match = re.search(r"####\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", candidate)
        if match:
            return match.group(1).replace(",", "").rstrip(".")

    for candidate in (text, cleaned):
        match = list(re.finditer(r"\\boxed\{\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)\s*\}", candidate))
        if match:
            return match[-1].group(1).replace(",", "").rstrip(".")

    for candidate in (text, cleaned):
        match = re.search(r"(?i)answer\s*(?:is|=|:)?\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", candidate)
        if match:
            return match.group(1).replace(",", "").rstrip(".")

    for candidate in (text, cleaned):
        match = re.search(r"(?im)^\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)\s*\.?\s*$", candidate)
        if match:
            return match.group(1).replace(",", "").rstrip(".")

    numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", cleaned)
    return numbers[-1].replace(",", "").rstrip(".") if numbers else None


def extract_numbers(text: str) -> List[str]:
    """Extract every number in text, normalized (commas stripped) for comparison."""
    if not text:
        return []
    return [n.replace(",", "") for n in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)]


def has_numeric_grounding(question: str, reasoning_text: str, early_fraction: float = 0.3) -> bool:
    """Cheap regex sanity check: does the model's early reasoning reference at
    least one number actually mentioned in the question?

    This is a pipeline-health signal, not a correctness check. It is designed
    to catch gross misreads cheaply — wrong question reaching the model,
    garbled/corrupted generation, a KV relay hop handing over the wrong
    context — the kind of bug that otherwise takes hours of manual JSON
    archaeology to spot. It deliberately does NOT try to be a precise
    verifier: a question with no numbers, or reasoning that references a real
    question number in different shorthand (e.g. "50k" for "50,000"), is not
    flagged — false positives would make the signal useless to act on.
    """
    q_numbers = set(extract_numbers(question))
    if not q_numbers:
        return True  # nothing to ground against — don't flag

    if not reasoning_text:
        return False

    cutoff = max(1, int(len(reasoning_text) * early_fraction))
    early_numbers = set(extract_numbers(reasoning_text[:cutoff]))
    return bool(q_numbers & early_numbers)


from lakv.quality import extract_choice  # noqa: E402


def score_sample(dataset_name: str, raw_text: str, gold, aliases=None) -> tuple:
    """Dispatch to the right extraction/comparison for this dataset.

    GSM8K: numeric extract_answer() + strict string equality (unchanged
    behavior). HotpotQA (or any non-gsm8k dataset): text-span
    extract_qa_answer() + normalized exact-match, plus token-F1 as a partial-
    credit signal that GSM8K's numeric answers have no equivalent for.
    Returns (predicted, correct, f1_or_none).
    """
    gold_s = str(gold).strip()
    if dataset_name == "gsm8k":
        pred = extract_answer(raw_text)
        # extract_answer drops thousands separators, so the gold must too ("2,125"), or it can never match.
        ok = pred is not None and pred.strip() == gold_s.replace(",", "")
        return pred, ok, None
    if dataset_name == "mmlupro":
        pred = extract_option_letter(raw_text)
        ok = pred is not None and pred == gold_s
        return pred, ok, float(ok)
    if dataset_name == "quality":
        pred = extract_choice(raw_text)
        ok = pred is not None and pred == gold_s
        return pred, ok, float(ok)

    pred = extract_qa_answer(raw_text)
    # aliases (MuSiQue's answer_aliases): correct if the prediction matches any accepted answer; F1 is the best one.
    # Without aliases this is the gold alone, as before (the standard SQuAD/MuSiQue max-over-golds rule).
    golds = [gold_s] + [str(a).strip() for a in (aliases or []) if str(a).strip()]
    ok = any(exact_match_score(pred, g) for g in golds)
    f1 = max(f1_score(pred, g) for g in golds)
    return pred, ok, f1


def is_malformed(text: str) -> bool:
    if not text:
        return True
    # Too many repeated punctuations
    if re.search(r"[!?.]{4,}", text):
        return True
    # Or split digits
    if re.search(r"(?<=\d)[^\d,\.\-\s]+(?=\d)", text):
        return True
    return False


def d3_hop_counts(per_sample: List[dict]) -> Dict[str, int]:
    """D3 only (empty without D3 data): how many relayed turns hit the token cap (and had a stop token appended), and how
    many turns were relayed. Part of every cell summary, the running one and the completed one."""
    if not any("d3" in sample for sample in per_sample):
        return {}
    return {"d3_capped_hops": sum(1 for sample in per_sample for entry in sample.get("d3", []) if entry["capped"]),
            "d3_relayed_hops": sum(len(sample.get("d3", [])) for sample in per_sample)}


NEWLINE_INDENT = "\n  "


class Evaluator:
    # Class-level default, so an Evaluator made without __init__ (tests do this) still has every switch off.
    switches: ProtocolSwitches = ProtocolSwitches()

    def __init__(self, model, tokenizer, device="cuda", switches: Optional[ProtocolSwitches] = None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        # Protocol v2 switches (docs/PROTOCOL_V2.md). None or all-off = the pipeline behaves exactly as before.
        self.switches = switches if switches is not None else ProtocolSwitches()

    # ── pipeline factories ────────────────────────────────────────────────

    @staticmethod
    def _apply_arch(preset: PipelineConfig, arch: str) -> None:
        if arch == "legacy":
            return
        if arch != "two_agent":
            raise ValueError(f"Unknown arch: {arch}")

        preset.n_agents = 2
        preset.system_prompts = list(TWO_AGENT_BENCH_PROMPTS[preset.dataset])
        preset.intermediate_max_new_tokens = 64
        preset.final_max_new_tokens = 16

    def _b1_donor_for(self, all_results: Dict[str, dict], cfg_name: str, question: str, idx: int, donor_sources: dict,
                      store: DonorRecordStore) -> Dict[int, dict]:
        """B1: the shared donor record of one question for a wrong arm (cache or text).

        Targets are the real cache arm's stream lengths per hop, in cache positions and re-encoded tokens; the record is drawn
        once per question, from the pool, so the wrong cache arm and the wrong text arm carry the same donor. A question with no
        donor in both channels at some hop is skipped by both."""
        base, _is_text = split_text_stream(cfg_name)
        real_config = base[: -len("_audit_length_matched")]
        real_cell = all_results.get(real_config)
        relay = None
        for sample in (real_cell or {}).get("per_sample", []):
            if sample["idx"] == idx and not sample.get("skipped") and sample.get("b1_relay") is not None:
                relay = sample["b1_relay"]
        if relay is None:
            raise DonorUnavailable(f"no stream lengths recorded by the real arm {real_config} for this question")
        targets = {int(hop): (int(entry["cache_len"]), int(entry["text_len"])) for hop, entry in relay.items()}
        pool_key = parse_audit_config_name(base)[1]
        pool = donor_sources[(pool_key, "length_matched")].pool
        record = store.get_or_build(pool, make_question_key(question), targets, getattr(self, "_audit_donor_seed", 0))
        reason = first_unavailable(record)
        if reason is not None:
            raise DonorUnavailable(reason, {"mode": "length_matched", "channel": "b1", "record": record})
        return record

    @staticmethod
    def _filler_lengths_for(all_results: Dict[str, dict], cfg_name: str, idx: int) -> List[Optional[int]]:
        """D2: the cache length per hop of the real arm on question `idx`, for the filler arm `cfg_name`.

        A question the real arm has no length for (skipped, out of memory) cannot be matched: it is recorded as skipped."""
        real_config = filler_real_config(cfg_name)
        lengths = real_arm_cache_lengths(all_results.get(real_config), idx)
        if lengths is None:
            raise DonorUnavailable(f"no cache length recorded by the real arm {real_config} for this question")
        return lengths

    @staticmethod
    def _donor_pool_key(cfg_name: str):
        """(pool key, directory mode) of the donor pool a config reads, or None. All length-matched-like arms
        (length_matched and the lm_* corruption arms) share one directory, so they share one key."""
        config_name = split_text_stream(cfg_name)[0]
        mode = parse_audit_config_name(config_name)[2]
        pool_key = donor_pool_key(config_name)
        length_matched_like = mode == "length_matched" or uses_length_matched_donor(mode)
        if length_matched_like:
            return (pool_key, "length_matched")
        if mode in ("matched_passages", "matched_wrong_answer"):
            return (pool_key, mode)
        return None

    def _delete_finished_pools(self, configs_to_run, partial_path: Path, delete_pool_after_cell: bool) -> None:
        """--delete_pool_after_cell: delete a pool this run built once every config that reads it is saved as completed.

        "Saved" is checked on disk: the checkpoint file is read back and each of those configs must say completed. A pool
        that was reused from an earlier run is never in `_created_pool_dirs`, so it is never deleted."""
        created = getattr(self, "_created_pool_dirs", {})
        if not delete_pool_after_cell or not created:
            return
        saved = json.loads(Path(partial_path).read_text(encoding="utf-8"))
        for key, directory in list(created.items()):
            users = [cfg for cfg in configs_to_run if self._donor_pool_key(cfg) == key]
            if not users:
                continue
            if not all(saved.get(cfg, {}).get("summary", {}).get("status") == "completed" for cfg in users):
                continue
            freed = delete_pool_directory(directory)
            del created[key]
            print(f"[Evaluator] Deleted the pool {directory} ({freed / 1e9:.3f} GB) after {', '.join(users)} "
                  f"completed (--delete_pool_after_cell)")

    def _pool_fingerprint(self, pool_key, held, pool_size, profile_path, arch, dataset_name, greedy, n_samples=0,
                          hide_seed=0) -> dict:
        """The fingerprint of the length-matched pool this run needs (lakv/pool_fingerprint.py)."""
        pipe, _kind = self._build_pipeline(pool_key, profile_path, arch=arch, dataset=dataset_name, greedy=greedy)
        fingerprint = build_fingerprint(self.model, self.tokenizer, dataset_name, pool_key,
                                        getattr(pipe, "config", None), self.switches,
                                        [sample["question"] for sample in held], pool_size,
                                        held_out_start=n_samples)
        if split_hide_suffix(pool_key, AUDIT_MODE_SUFFIXES)[1] is not None:
            # Which passages each donor's receivers saw. Other pools keep their old fingerprint.
            fingerprint["hide_seed"] = int(hide_seed)
        return fingerprint

    @staticmethod
    def _run_donor_chain(pipe, pool_key: str, sample: dict, hide_seed: int) -> None:
        """Run one held-out question, hiding passages from its receivers if the pool key has a hide suffix."""
        hide = split_hide_suffix(pool_key, AUDIT_MODE_SUFFIXES)[1]
        if hide is None:
            pipe.run(sample["question"])
            return
        view, _info = make_receiver_question(sample["question"], sample.get("gold_titles"), hide, hide_seed)
        pipe.run(sample["question"], receiver_question=view)

    @staticmethod
    def _refuse_to_overwrite_other_setup(directory: Path, expected: dict) -> None:
        """A pool that is about to be rebuilt (incomplete, or another size) is deleted first. Do not delete one that
        was built for a different setup: it may be somebody's finished pool. Only the donor count may differ."""
        found = read_fingerprint(directory)
        if found is not None and not differs_only_in_donor_count(expected, found):
            raise PoolFingerprintError(
                f"{directory} holds a pool built for a different setup; it would be deleted and rebuilt, so this run "
                f"stops instead:" + NEWLINE_INDENT + NEWLINE_INDENT.join(fingerprint_differences(expected, found))
                + NEWLINE_INDENT + "Use another --donor_pool_dir (nothing was deleted).")

    def _check_resume_switches(self, all_results: Dict[str, dict]) -> None:
        """Refuse to resume a partial run that was started with other protocol switches (cells would not be comparable).

        A cell saved before switches were recorded has no list and counts as "none on" (protocol v1)."""
        current = self.switches.enabled()
        for cfg_name, result in all_results.items():
            saved = result["summary"].get("protocol_switches_on", [])
            if saved != current:
                raise ValueError(f"cannot resume: {cfg_name} was run with switches {saved}, this run has {current}")

    def _apply_protocol_switches(self, preset: PipelineConfig, arch: str) -> None:
        """Copy the protocol switches (docs/PROTOCOL_V2.md) onto a chain pipeline's config. All off = no change."""
        preset.fix_d3 = self.switches.fix_d3
        preset.fix_d1_hop0 = self.switches.fix_d1_hop0
        preset.fix_d1_receivers = self.switches.fix_d1_receivers
        preset.fix_d11 = self.switches.fix_d11
        preset.b1 = self.switches.b1
        if self.switches.fix_d4:
            if arch != "legacy":
                raise ValueError("fix_d4 is defined for the three-agent chain (--arch legacy) only")
            preset.system_prompts = neutral_prompt_set(preset.dataset, self.switches.d4_wording)

    def _build_pipeline(self, cfg_name: str, profile_path: Optional[str], arch: str = "legacy",
                        dataset: str = "gsm8k", greedy: bool = False,
                        audit_pools: Optional[Dict[str, KVAuditPool]] = None,
                        record_audit_pool: Optional[KVAuditPool] = None,
                        donor_sources: Optional[dict] = None):
        """Return a pipeline for cfg_name. Handles standard presets, ablations, single-agent,
        and causal-audit variants (<base>_audit_zeroed / _audit_random / _audit_mismatched,
        base in AUDIT_BASE_CONFIGS — see Phase 1 of the research-extensions plan).

        greedy=True forces do_sample=False on every config. Since commit c0802cb the
        presets are greedy already (PipelineConfig.generation_kwargs["do_sample"] is
        False, lakv/pipeline.py), so greedy=False means "no override" and does NOT
        sample; temperature and top_p are kept only for when sampling is turned on.
        (An earlier version of this comment said the presets sample, with
        temperature 0.6; that was true of commit 1890b6a and is no longer.)

        audit_pools: {base_config_name: KVAuditPool}, required when cfg_name
        is a "*_audit_mismatched" variant — built ahead of time by
        run_experiment's held-out pre-pass, never by this method.
        record_audit_pool: when given, cfg_name is built as a PLAIN (non-
        audited) pipeline that records its real relayed KV into this pool
        instead of scoring anything — used only by _build_audit_pool's own
        pre-pass. Mutually exclusive with cfg_name being an audit variant.
        """
        import random as _random

        # Relay-necessity curve: the pipeline for A_hide50 / A_hidegold1 (and their _audit_dropped
        # forms) is the plain A / A_audit_dropped pipeline; the evaluator hands the receivers a
        # reduced view per sample (run(..., receiver_question=...)). _hide100 is rewritten to the
        # existing _nopass config here, so the two are the same code path by construction.
        _orig_cfg_name = cfg_name
        cfg_name, _hide = split_hide_suffix(cfg_name, AUDIT_MODE_SUFFIXES)
        if _hide is not None:
            validate_hide_config(cfg_name, _hide, _orig_cfg_name)
        if _hide is not None and self.switches.b1:
            raise ValueError(f"{_orig_cfg_name!r}: B1 (--b1) is not supported with a hide suffix")
        cfg_name, text_stream = split_text_stream(cfg_name)   # B1: "A_nopass_text[_audit_length_matched]"
        if text_stream and not self.switches.b1:
            raise ValueError(f"{_orig_cfg_name!r} is a B1 text-stream arm: turn on --b1")

        if cfg_name in ("single_agent", "single_agent_matched"):
            from lakv_v2.pipeline.single_agent import SingleAgentPipeline, SingleAgentPipelineConfig
            cfg = SingleAgentPipelineConfig(dataset=dataset)
            if cfg_name == "single_agent_matched":
                # Matched-budget variant: same final-hop token cap as the
                # KV-relay configs (PipelineConfig.final_max_new_tokens,
                # 512 — kept there rather than raised, to avoid the OOM this
                # GPU hits above ~4 samples of Config A at 1536). Use this
                # for the primary single_agent vs. KV-relay comparison;
                # "single_agent" (1536) stays available as a secondary,
                # unconstrained-ceiling reference, not the headline number.
                cfg.max_new_tokens = 512
            if greedy:
                cfg.do_sample = False
            return SingleAgentPipeline(self.model, self.tokenizer, cfg, self.device), "single"

        # NOTE: plain "text_agent" used to be special-cased here, returning a
        # pipeline with no pool recorder. That silently broke the held-out
        # pre-pass for "text_agent_audit_mismatched" (empty pool). Every
        # text_agent variant, including the plain one, now goes through the
        # parse_audit_config_name branch below.
        if cfg_name in ABLATION_CONFIGS or cfg_name in LAYER_BAND_CONFIGS:
            spec = ABLATION_CONFIGS.get(cfg_name) or LAYER_BAND_CONFIGS[cfg_name]
            indices = resolve_ablation_indices(spec, self.model.config.num_hidden_layers)

            # Build a fake profile where Tier 3 = dropped, Tier 1 = kept
            from lakv.calibration_profiler import LayerProfile  # was never imported: any ablation config crashed when a profile path was given
            profile = LayerProfile.load(profile_path) if profile_path else None
            preset = PipelineConfig(
                use_layer_selection=True,
                compression_mode="none",
                use_offset_correction=False,
                reconstruction_strategy="zeros",
                profile_path=profile_path,
                _custom_layer_indices=indices,
                dataset=dataset,
                receiver_sees_passages=spec.get("receiver_sees_passages", True),
            )
            self._apply_arch(preset, arch)
            if greedy:
                preset.generation_kwargs = dict(preset.generation_kwargs, do_sample=False)
            self._apply_protocol_switches(preset, arch)
            pipe = LAKVPipeline(self.model, self.tokenizer, preset, self.device,
                                custom_layer_indices=indices)
            return pipe, "multi"

        if cfg_name in REGION_CONFIGS:
            rspec = REGION_CONFIGS[cfg_name]
            pipe, ptype = self._build_pipeline(rspec["base"], profile_path, arch=arch, dataset=dataset,
                                               greedy=greedy)
            pipe.config.mask_region = rspec["mask"]
            return pipe, ptype

        # Causal-audit / passage-ablation variant? See parse_audit_config_name.
        base_name, pool_key, audit_mode, nopass = parse_audit_config_name(cfg_name)
        if _hide is not None:
            pool_key = donor_pool_key(_orig_cfg_name)   # this hide level's own donors
        receiver_sees_passages = not nopass
        if audit_mode in FILLER_MODES:
            if not self.switches.fix_d2:
                raise ValueError(f"{cfg_name!r} is a D2 arm: turn on --fix_d2")
            if base_name != "A":
                raise ValueError(f"{cfg_name!r}: filler arms are defined for the uncompressed chain A (A_nopass) only")
        if text_stream and base_name != "A":
            raise ValueError(f"{_orig_cfg_name!r}: text-stream arms are defined for the uncompressed chain A (A_nopass) only")
        maskzero = split_maskzero(cfg_name)[1]
        if maskzero and (base_name != "A" or not (audit_mode == "mismatched" or is_corruption_mode(audit_mode))):
            raise ValueError(f"{cfg_name!r}: _maskzero is defined only for the A chain with a corruption "
                             f"(_audit_real_*/_audit_lm_*) or _audit_mismatched audit mode.")

        # Text-relay variants ("text_agent_audit_dropped", "text_agent_nopass",
        # "text_agent_audit_mismatched", ...): the wrong-text control.
        if base_name in ("text_agent", "text_agent_matched"):
            from lakv_v2.pipeline.text_agent import TextAgentPipeline, TextAgentPipelineConfig
            if audit_mode not in ("none", "dropped", "mismatched"):
                raise ValueError(
                    f"{cfg_name!r}: text relay only supports the dropped/mismatched "
                    f"audit modes (zeroed/random have no text analogue)."
                )
            text_pool = None
            if audit_mode == "mismatched":
                if not audit_pools or pool_key not in audit_pools:
                    raise ValueError(
                        f"{cfg_name!r} requires a pre-built text pool for {pool_key!r} "
                        f"(built by run_experiment's held-out pre-pass)."
                    )
                text_pool = audit_pools[pool_key]
            tcfg = TextAgentPipelineConfig(
                dataset=dataset, text_audit_mode=audit_mode,
                receiver_sees_passages=receiver_sees_passages,
                audit_donor_seed=getattr(self, "_audit_donor_seed", 0),
            )
            if self.switches.fix_d4:
                tcfg.system_prompts = neutral_prompt_set(dataset, self.switches.d4_wording)
            tcfg.fix_d3 = self.switches.fix_d3
            tcfg.fix_d1_hop0 = self.switches.fix_d1_hop0
            if self.switches.fix_d7:
                # D7: the text relay decodes like the kv arms: the A preset's penalty and final token budget.
                tcfg.fix_d7 = True
                tcfg.repetition_penalty = PRESETS["A"].generation_kwargs["repetition_penalty"]
                tcfg.final_max_new_tokens = PRESETS["A"].final_max_new_tokens
            if base_name == "text_agent_matched":
                # Matched-budget variant (from feat/lakv_nvidia dd612b6): same
                # final-hop token cap as the KV-relay configs (512) instead of
                # text_agent's default 1536. Intermediate hops already match.
                tcfg.final_max_new_tokens = 512
            if greedy:
                tcfg.do_sample = False
            return TextAgentPipeline(self.model, self.tokenizer, tcfg, self.device,
                                     text_pool=text_pool,
                                     record_text_pool=record_audit_pool), "text"

        if base_name not in PRESETS or PRESETS[base_name] is None:
            raise ValueError(f"Unknown config: {cfg_name!r}")

        # Standard preset. PRESETS entries were built at module-load time with
        # the gsm8k default, so system_prompts is already populated by
        # PipelineConfig.__post_init__ — reassign directly rather than
        # clearing it back to None, since __post_init__ only fills a None.
        preset = copy.deepcopy(PRESETS[base_name])
        preset.dataset = dataset
        preset.system_prompts = list(PROMPT_SETS[dataset])
        preset.causal_audit_mode = audit_mode
        preset.mask_modified_positions = maskzero
        preset.receiver_sees_passages = receiver_sees_passages
        if text_stream:
            preset.relay_channel = "text_stream"
        preset.audit_donor_seed = getattr(self, "_audit_donor_seed", 0)
        self._apply_arch(preset, arch)
        if preset.use_layer_selection or preset.compression_mode == "adaptive":
            preset.profile_path = profile_path
        if greedy:
            preset.generation_kwargs = dict(preset.generation_kwargs, do_sample=False)
        self._apply_protocol_switches(preset, arch)

        audit_pool = None
        if audit_mode == "mismatched":
            if not audit_pools or pool_key not in audit_pools:
                raise ValueError(
                    f"{cfg_name!r} requires a pre-built KVAuditPool for base config "
                    f"{pool_key!r}, but none was provided — this should have been built "
                    f"by run_experiment's held-out pre-pass before reaching _build_pipeline."
                )
            audit_pool = audit_pools[pool_key]

        donor_source = None
        if audit_mode in DONOR_SOURCE_MODES or is_corruption_mode(audit_mode):
            if base_name not in AUDIT_NEW_MODE_BASES:
                raise ValueError(
                    f"{cfg_name!r}: matched-donor audit modes are implemented for base config(s) "
                    f"{AUDIT_NEW_MODE_BASES} only (got {base_name!r}).")
            if audit_mode == "self_replay":
                from lakv.donor_traces import SelfReplaySource
                donor_source = SelfReplaySource()
            elif is_corruption_mode(audit_mode) and not uses_length_matched_donor(audit_mode):
                donor_source = None  # real_*: operator on the real cache, no donor needed
            else:
                if not donor_sources or (pool_key, audit_mode) not in donor_sources:
                    raise ValueError(
                        f"{cfg_name!r} requires a donor source for {(pool_key, audit_mode)!r}, built by "
                        f"run_experiment's pre-pass (_build_donor_sources) before reaching _build_pipeline.")
                donor_source = donor_sources[(pool_key, audit_mode)]

        pipe = LAKVPipeline(self.model, self.tokenizer, preset, self.device,
                            audit_pool=audit_pool, record_audit_pool=record_audit_pool,
                            donor_source=donor_source)
        return pipe, "multi"

    def _open_donor_pool(self, directory):
        """Open the length-matched pool in `directory`. A subclass can use another kind of pool."""
        return DiskKVAuditPool.open(directory)

    def _new_donor_pool(self, directory, hop2_only: bool):
        """An empty length-matched pool in `directory`. A subclass can use another kind of pool."""
        return DiskKVAuditPool(directory, hop2_only=hop2_only)

    def _build_donor_sources(self, configs_to_run, samples, dataset, n_samples, profile_path, arch,
                             dataset_name, greedy, base_seed, out, donor_pool_dir, pool_size,
                             pool_hop2_only=False, accept_unfingerprinted_pool=False, hide_seed=0):
        """Pre-pass for the matched-donor modes (UNTESTED ON GPU).

        length_matched -> disk-backed pool of `pool_size` held-out questions'
        real caches (reused on resume if its index is marked complete).
        matched_passages / matched_wrong_answer -> token-id traces for every
        SCORED question (reused per question on resume). Returns
        {(pool_key, mode): donor_source}.
        """
        from lakv.donor_traces import (LengthMatchedSource, TraceReplaySource, TraceStore,
                                       donor_dir_name, generate_donor_traces)
        sources = {}
        self._created_pool_dirs = {}   # pools THIS call built (never one it reused): --delete_pool_after_cell
        root = Path(donor_pool_dir) if donor_pool_dir else Path(out) / "audit_pool"
        needs = set()
        for c in configs_to_run:
            config_name = split_text_stream(c)[0]
            mode = parse_audit_config_name(config_name)[2]
            pool_key = donor_pool_key(config_name)
            if mode in ("length_matched", "matched_passages", "matched_wrong_answer") or uses_length_matched_donor(mode):
                needs.add((pool_key, mode))
        for pool_key, mode in sorted(needs):
            base = parse_audit_config_name(split_hide_suffix(pool_key, AUDIT_MODE_SUFFIXES)[0])[0]
            if base not in AUDIT_NEW_MODE_BASES:
                raise ValueError(f"matched-donor mode {mode!r} supports base config(s) "
                                 f"{AUDIT_NEW_MODE_BASES} only (got {base!r}).")
            lm_like = mode == "length_matched" or uses_length_matched_donor(mode)
            # lm_<op><pct> corruption arms share the length_matched pool directory
            d = root / pool_key / donor_dir_name("length_matched" if lm_like else mode, base_seed)
            if lm_like:
                pool = self._open_donor_pool(d)
                held = dataset[n_samples:n_samples + pool_size]
                expected = self._pool_fingerprint(pool_key, held, pool_size, profile_path, arch, dataset_name, greedy,
                                                  n_samples, hide_seed)
                # Reuse only a COMPLETE pool of exactly the requested size for both
                # relayed hops, built for this same setup (fingerprint); anything else
                # (e.g. a 30-donor smoke-test pool when 100 are requested) is rebuilt,
                # never silently reused.
                if pool.complete and pool.size(1) == pool_size and pool.size(2) == pool_size:
                    check_pool_fingerprint(d, expected, accept_unfingerprinted_pool)
                    print(f"[Evaluator] Re-using complete length_matched pool ({pool_size} donors) at {d}")
                else:
                    self._refuse_to_overwrite_other_setup(d, expected)
                    if len(held) < pool_size:
                        raise ValueError(
                            f"length_matched needs {pool_size} held-out examples beyond n_samples={n_samples}, "
                            f"only {len(held)} available (load n_samples + {pool_size}).")
                    shutil.rmtree(d, ignore_errors=True)
                    pool = self._new_donor_pool(d, pool_hop2_only)
                    write_fingerprint(d, expected)
                    print(f"[Evaluator] Building disk-backed length_matched pool for {pool_key!r}: "
                          f"{pool_size} held-out chains -> {d}")
                    pipe, _ = self._build_pipeline(pool_key, profile_path, arch=arch, dataset=dataset_name,
                                                   greedy=greedy, record_audit_pool=pool)
                    for j, hs in enumerate(held):
                        self._run_donor_chain(pipe, pool_key, hs, hide_seed)
                        if (j + 1) % 10 == 0:
                            print(f"  [pool] {j + 1}/{pool_size}")
                    pool.mark_complete()
                    self._created_pool_dirs[(pool_key, "length_matched")] = d
                # B1: the wrong cache arm and the wrong text arm read ONE donor record (lakv/b1.py) instead of drawing donors.
                sources[(pool_key, mode)] = RecordedDonorSource(pool) if self.switches.b1 else LengthMatchedSource(pool)
            else:
                store = TraceStore(d)
                print(f"[Evaluator] Generating {mode} donor traces for {pool_key!r} "
                      f"({len(samples)} scored questions) -> {d}")
                pipe, _ = self._build_pipeline(pool_key, profile_path, arch=arch, dataset=dataset_name,
                                               greedy=greedy)
                counts = generate_donor_traces(pipe, samples, mode, store, base_seed)
                print(f"[Evaluator] {mode} traces: {counts}")
                sources[(pool_key, mode)] = TraceReplaySource(store, mode)
        return sources

    def _build_audit_pool(self, base_cfg_name: str, profile_path: Optional[str],
                          held_out_samples: List[dict], arch: str = "legacy",
                          dataset_name: str = "gsm8k", greedy: bool = False) -> KVAuditPool:
        """Run base_cfg_name (plain, causal_audit_mode='none') over held_out_samples,
        recording every hop's REAL relayed KV into a fresh KVAuditPool.

        held_out_samples must never overlap with the examples actually being
        scored in the same run — see run_experiment, which slices them from
        beyond the scored n_samples range specifically so "mismatched" mode
        can never sample a question's own content back to itself.
        """
        if parse_audit_config_name(base_cfg_name)[0] in ("text_agent", "text_agent_matched"):
            # Text-relay pool: {hop_idx: [decoded text per held-out question]},
            # recorded by a plain (unaudited) text pipeline.
            text_pool: Dict[int, List[str]] = {}
            pipe, _ = self._build_pipeline(base_cfg_name, profile_path, arch=arch,
                                           dataset=dataset_name, greedy=greedy,
                                           record_audit_pool=text_pool)
            for s in held_out_samples:
                pipe.run(s["question"])
            return text_pool
        pool = KVAuditPool(max_size_per_agent=len(held_out_samples))
        pipe, pipe_type = self._build_pipeline(base_cfg_name, profile_path, arch=arch,
                                               dataset=dataset_name, greedy=greedy,
                                               record_audit_pool=pool)
        assert pipe_type == "multi", (
            f"_build_audit_pool only supports KV-relay base configs (got {base_cfg_name!r}, "
            f"pipe_type={pipe_type!r}) — single_agent/text_agent have no KV handoff to record."
        )
        for s in held_out_samples:
            pipe.run(s["question"])
        # Logging only: remember each donor's offset into the held-out slice
        # (dataset index = n_scored + offset) so the per-sample audit log can
        # say which question's cache was substituted.
        from lakv.anchor_table import question_key as _qkey
        pool.donor_heldout_offsets = {_qkey(hs["question"]): j for j, hs in enumerate(held_out_samples)}
        return pool

    def run_experiment(self, dataset, profile_path, configs_to_run=None,
                       n_samples=100, output_dir="results/", checkpoint_every=5,
                       resume=False, arch: str = "legacy", print_raw_outputs: bool = False,
                       dataset_name: str = "gsm8k", greedy: bool = False,
                       audit_donor_seed: int = 0,
                       length_matched_pool_size: int = AUDIT_LENGTH_MATCHED_POOL_SIZE,
                       donor_pool_dir: Optional[str] = None,
                       hide_seed: int = 0,
                       dataset_provenance: Optional[dict] = None,
                       pool_hop2_only: bool = False,
                       accept_unfingerprinted_pool: bool = False,
                       delete_pool_after_cell: bool = False):
        # Seed for the mismatched-condition donor draw; 0 reproduces all
        # earlier runs. Read by _build_pipeline via self._audit_donor_seed.
        self._audit_donor_seed = audit_donor_seed
        print(f"[Evaluator] {describe_switches(self.switches)}")
        if configs_to_run is None:
            # E (layer selection + adaptive compression + anchor-table offset
            # correction) was defined in PRESETS but missing from this default
            # list, so a plain `--mode experiment` run with no --configs never
            # exercised it. Added so it runs head-to-head with the others.
            configs_to_run = ["single_agent", "A", "B_int8", "B_int4", "C", "D", "E", "E_int8"]

        samples = dataset[:n_samples]

        # ── causal-audit pre-pass: build a held-out KVAuditPool for every
        # base config that has a "*_audit_mismatched" variant requested. Must
        # happen BEFORE the main loop below, and must draw from examples
        # beyond samples (dataset[n_samples:...]), never from samples itself
        # — the whole point of "mismatched" mode is that its substitute
        # content is never the current question's own. If the caller didn't
        # load enough extra examples for this (see run.py, which reserves
        # AUDIT_MISMATCHED_POOL_SIZE extra when a mismatched config is
        # requested), fail loudly here rather than building an
        # under-sized/degenerate pool silently.
        audit_pools: Dict[str, KVAuditPool] = {}
        mismatched_bases = sorted({
            split_maskzero(cfg)[0][: -len("_audit_mismatched")]
            for cfg in configs_to_run if split_maskzero(cfg)[0].endswith("_audit_mismatched")
        })
        if mismatched_bases:
            held_out = dataset[n_samples:n_samples + AUDIT_MISMATCHED_POOL_SIZE]
            if len(held_out) < AUDIT_MISMATCHED_POOL_SIZE:
                raise ValueError(
                    f"Need {AUDIT_MISMATCHED_POOL_SIZE} held-out examples beyond "
                    f"n_samples={n_samples} to build a causal-audit pool for "
                    f"{mismatched_bases}, but only {len(held_out)} are available "
                    f"(dataset has {len(dataset)} total). Load more examples — "
                    f"e.g. n_samples + {AUDIT_MISMATCHED_POOL_SIZE} from the dataset loader."
                )
            for base in mismatched_bases:
                print(f"[Evaluator] Building causal-audit KV pool for '{base}' "
                      f"from {len(held_out)} held-out examples (never among the {n_samples} scored)...")
                audit_pools[base] = self._build_audit_pool(
                    base, profile_path, held_out, arch=arch,
                    dataset_name=dataset_name, greedy=greedy)

        out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)

        donor_sources = self._build_donor_sources(
            configs_to_run, samples, dataset, n_samples, profile_path, arch, dataset_name, greedy,
            audit_donor_seed, out, donor_pool_dir, length_matched_pool_size, pool_hop2_only=pool_hop2_only,
            accept_unfingerprinted_pool=accept_unfingerprinted_pool, hide_seed=hide_seed)

        partial_path = out / "experiment_results.partial.json"
        all_results = {}

        # ── resume: load prior partial checkpoint ─────────────────────────────
        if resume and partial_path.exists():
            with open(partial_path) as f:
                all_results = json.load(f)
            self._check_resume_switches(all_results)
            completed = [c for c, d in all_results.items() if d["summary"].get("status") == "completed"]
            print(f"[Evaluator] Resuming — already completed: {completed or 'none'}")

        check_filler_order(configs_to_run, list(all_results))
        if self.switches.b1:
            check_b1_order(configs_to_run, list(all_results))
        b1_store = DonorRecordStore()

        def _write_partial_file():
            with open(partial_path, "w") as f:
                json.dump(all_results, f, indent=2, default=str)
            _write_skipped_file()

        def _write_skipped_file():
            with open(out / "skipped_questions.json", "w") as f:
                json.dump(skipped_questions_report(all_results, len(samples)), f, indent=2, default=str)
            if self.switches.b1 and b1_store.records:
                b1_store.save(out / "b1_donors.json")
            if self.switches.report_d9:
                with open(out / "d9_report.json", "w") as f:
                    json.dump(d9_report(all_results, len(samples)), f, indent=2, default=str)

        def _update_running_summary(cfg_name: str, per_sample: List[dict], correct: int):
            n_done = len(per_sample)
            if n_done == 0:
                summary = {
                    "config": cfg_name,
                    "accuracy": 0.0,
                    "mean_compressed_mb": 0.0,
                    "mean_compression_ratio": 0.0,
                    "mean_layers_transmitted": 0.0,
                    "mean_latency_seconds": 0.0,
                    "parse_failures": 0,
                    "malformed_output_rate": 0.0,
                    "numeric_grounding_failures": 0,
                    "mean_f1": None,
                    "n_correct": 0,
                    "n_samples": 0,
                    "n_expected": len(samples),
                    "status": "running",
                    "protocol_switches_on": self.switches.enabled(),
                }
                all_results[cfg_name] = {"summary": summary, "per_sample": per_sample}
                return

            n_skipped = sum(1 for x in per_sample if x.get("skipped"))
            n_eff = max(n_done - n_skipped, 1)
            mean_latency = sum(x["latency_s"] for x in per_sample) / n_eff
            mean_comp = sum(x["compressed_mb"] for x in per_sample) / n_eff
            mean_ratio = sum(x["compression_ratio"] for x in per_sample) / n_eff
            parse_failures = sum(1 for x in per_sample if x["predicted"] is None and not x.get("skipped"))
            malformed_rate = sum(1 for x in per_sample if x["is_malformed"]) / n_eff
            grounding_failures = sum(1 for x in per_sample if x.get("numeric_grounding_failure"))
            f1_vals = [x["f1"] for x in per_sample if x.get("f1") is not None]
            mean_f1 = (sum(f1_vals) / len(f1_vals)) if f1_vals else None

            layers_vals = []
            for x in per_sample:
                hs = x.get("hop_stats", [])
                if hs:
                    layers_vals.append(sum(h["n_layers_transmitted"] for h in hs) / max(len(hs), 1))
            mean_layers = (sum(layers_vals) / len(layers_vals)) if layers_vals else 0.0

            summary = {
                "config": cfg_name,
                "accuracy": correct / n_eff,
                "mean_compressed_mb": mean_comp,
                "mean_compression_ratio": mean_ratio,
                "mean_layers_transmitted": mean_layers,
                "mean_latency_seconds": mean_latency,
                "parse_failures": parse_failures,
                "malformed_output_rate": malformed_rate,
                "numeric_grounding_failures": grounding_failures,
                "mean_f1": mean_f1,
                "n_correct": correct,
                "n_samples": n_done,
                "n_skipped": n_skipped,
                "n_expected": len(samples),
                "status": "running",
                "protocol_switches_on": self.switches.enabled(),
            }
            summary.update(d3_hop_counts(per_sample))
            all_results[cfg_name] = {"summary": summary, "per_sample": per_sample}

        try:
            for cfg_name in configs_to_run:
                # Skip configs already completed in a prior run
                if resume and cfg_name in all_results and all_results[cfg_name]["summary"].get("status") == "completed":
                    print(f"[Evaluator] Skipping {cfg_name} (already completed)")
                    continue

                pipe, pipe_type = self._build_pipeline(cfg_name, profile_path, arch=arch,
                                                        dataset=dataset_name, greedy=greedy,
                                                        audit_pools=audit_pools,
                                                        donor_sources=donor_sources)
                pipe.config.print_raw_outputs = print_raw_outputs
                _core_name, hide_spec = split_hide_suffix(cfg_name, AUDIT_MODE_SUFFIXES)
                if hide_spec is not None:
                    missing = [i for i, x in enumerate(samples) if not x.get("gold_titles")]
                    if missing:
                        raise ValueError(f"{cfg_name}: {len(missing)} dataset items have no gold_titles "
                                         f"(first idx {missing[:5]}); hide configs need the HotpotQA loader in run.py")
                print(f"\n{'='*60}\nRunning Config {cfg_name}"
                      + (f"  [hiding {hide_spec.suffix} from the receivers, hide_seed={hide_seed}]" if hide_spec else "")
                      + f"\n{'='*60}")

                # Restore partial progress for this config if resuming mid-config
                if resume and cfg_name in all_results and all_results[cfg_name]["summary"].get("status") == "running":
                    per_sample = all_results[cfg_name]["per_sample"]
                    correct = sum(1 for x in per_sample if x["correct"])
                    start_idx = len(per_sample)
                    print(f"[Evaluator] Resuming {cfg_name} from sample {start_idx}/{len(samples)}")
                else:
                    per_sample = []
                    correct = 0
                    start_idx = 0

                tot_comp = sum(x["compressed_mb"] for x in per_sample)
                tot_orig = sum(x.get("original_mb", 0.0) for x in per_sample)
                tot_ratio = sum(x["compression_ratio"] for x in per_sample)
                tot_layers = sum(
                    sum(h["n_layers_transmitted"] for h in x["hop_stats"]) / max(len(x["hop_stats"]), 1)
                    for x in per_sample if x.get("hop_stats")
                )
                tot_lat = sum(x["latency_s"] for x in per_sample)

                remaining = samples[start_idx:]
                for i_rel, s in enumerate(tqdm(remaining, desc=f"Config {cfg_name}", initial=start_idx, total=len(samples))):
                    i = start_idx + i_rel
                    t0 = time.time()

                    try:
                        is_gsm8k = dataset_name == "gsm8k"
                        gold = str(s["answer"]).strip()
                        if pipe_type == "single":
                            raw_answer = pipe.run(s["question"])
                            elapsed = time.time() - t0
                            pred, ok, f1 = score_sample(dataset_name, raw_answer, gold)
                            if ok: correct += 1
                            per_sample.append({"idx":i,"question":s["question"],"gold":gold,
                                "predicted":pred,"raw_answer":raw_answer,"correct":ok,"f1":f1,
                                "is_malformed":is_malformed(raw_answer) if is_gsm8k else False,
                                "numeric_grounding_failure": (not has_numeric_grounding(s["question"], raw_answer)) if is_gsm8k else False,
                                "compressed_mb":0.0,"original_mb":0.0,
                                "compression_ratio":0.0,"latency_s":elapsed,"hop_stats":[]})
                            tot_lat += elapsed
                        elif pipe_type == "text":
                            r = pipe.run(s["question"])
                            elapsed = time.time() - t0
                            pred, ok, f1 = score_sample(dataset_name, r.answer, gold)
                            if ok: correct += 1
                            reasoner_text = r.hop_texts[0] if r.hop_texts else None
                            # Reuse the KV-config fields (compressed_mb/original_mb/
                            # compression_ratio) to carry the text payload size, so
                            # the existing summary table/CSV need no schema changes
                            # and text_agent's payload shows up directly comparable
                            # to A-E's KV/hop MB in the same column. total_bytes is
                            # the sum of both inter-agent handoffs (Reasoner->
                            # Verifier, Verifier->Finalizer); mb below is per-hop
                            # mean to match how KV configs report per-hop MB.
                            nh = max(len(r.hop_bytes), 1)
                            total_mb = r.total_bytes / 1e6
                            per_sample.append({"idx":i,"question":s["question"],"gold":gold,
                                "predicted":pred,"raw_answer":r.answer,"correct":ok,"f1":f1,
                                "is_malformed":is_malformed(r.answer) if is_gsm8k else False,
                                "reasoner_text":reasoner_text,"hop_texts":r.hop_texts,
                                "numeric_grounding_failure": (not has_numeric_grounding(
                                    s["question"], reasoner_text if reasoner_text else r.answer)) if is_gsm8k else False,
                                "compressed_mb":total_mb,"original_mb":total_mb,
                                "compression_ratio":1.0,"latency_s":elapsed,"hop_stats":[],
                                "hop_latencies_s":r.hop_latencies,
                                **({"d3": list(pipe.last_run_d3_log)} if getattr(pipe, "last_run_d3_log", None) else {})})
                            tot_comp += total_mb/nh
                            tot_orig += total_mb/nh
                            tot_ratio += 1.0
                            tot_lat += elapsed
                        else:
                            hide_info = None
                            if getattr(pipe.config, "causal_audit_mode", "none") in FILLER_MODES:
                                pipe.filler_lengths = self._filler_lengths_for(all_results, cfg_name, i)
                            if self.switches.b1 and getattr(pipe.config, "causal_audit_mode", "none") == "length_matched":
                                pipe.b1_donor = self._b1_donor_for(all_results, cfg_name, s["question"], i,
                                                                   donor_sources, b1_store)
                            if hide_spec is not None:
                                rq, hide_info = make_receiver_question(
                                    s["question"], s.get("gold_titles"), hide_spec, hide_seed)
                                r = pipe.run(s["question"], receiver_question=rq)
                            else:
                                r = pipe.run(s["question"])
                            elapsed = time.time() - t0
                            pred, ok, f1 = score_sample(dataset_name, r.answer, gold)
                            if ok: correct += 1
                            nh = max(len(r.hop_stats), 1)
                            # r.hop_texts[0] is the Reasoner's full raw decoded text (hop 1),
                            # now captured separately from the Aggregator's terse final answer
                            # (r.answer) — grounding checks against reasoning text instead of
                            # a one-line "The answer is N." string.
                            reasoner_text = r.hop_texts[0] if r.hop_texts else None
                            per_sample.append({"idx":i,"question":s["question"],"gold":gold,
                                "predicted":pred,"raw_answer":r.answer,"correct":ok,"f1":f1,
                                "is_malformed":is_malformed(r.answer) if is_gsm8k else False,
                                "reasoner_text":reasoner_text,"hop_texts":r.hop_texts,
                                "numeric_grounding_failure": (not has_numeric_grounding(
                                    s["question"], reasoner_text if reasoner_text else r.answer)) if is_gsm8k else False,
                                "compressed_mb":r.total_compressed_mb,"original_mb":r.total_original_mb,
                                "compression_ratio":r.overall_compression_ratio,"latency_s":elapsed,
                                "hop_stats":[asdict(h) for h in r.hop_stats],
                                "finalizer_latency_s":r.finalizer_latency_seconds,
                                "offset_logs":list(pipe.last_run_offset_logs),
                                "audit_logs":list(getattr(pipe, "last_run_audit_logs", [])),
                                **({"d3": list(pipe.last_run_d3_log)} if getattr(pipe, "last_run_d3_log", None) else {}),
                                **({"relay_cache_lens": list(pipe.last_run_relay_lens)} if self.switches.fix_d2 else {}),
                                **({"b1_relay": dict(pipe.last_run_b1)} if self.switches.b1 else {}),
                                **({"hide": hide_info} if hide_info else {})})
                            tot_comp += r.total_compressed_mb/nh
                            tot_orig += r.total_original_mb/nh
                            tot_ratio += r.overall_compression_ratio
                            tot_layers += sum(h.n_layers_transmitted for h in r.hop_stats)/nh
                            tot_lat += elapsed
                    except DonorUnavailable as e:
                        # A donor required by this audit arm does not exist for
                        # this sample (e.g. length_matched: none within 5%).
                        # Recorded as skipped: not scored, excluded from the
                        # arm's accuracy denominator; stats pair on the rest.
                        gold = str(s["answer"]).strip()
                        print(f"  [skip] Config {cfg_name} sample {i}: {e.reason}")
                        per_sample.append({"idx":i,"question":s["question"],"gold":gold,
                            "predicted":None,"raw_answer":None,"correct":None,"f1":None,
                            "is_malformed":False,"numeric_grounding_failure":False,
                            "compressed_mb":0.0,"original_mb":0.0,"compression_ratio":0.0,
                            "latency_s":0.0,"hop_stats":[],"skipped":True,"skip_reason":e.reason,
                            "audit_logs":list(getattr(pipe, "last_run_audit_logs", [])) + [e.log]})
                    except (torch.OutOfMemoryError, RuntimeError) as e:
                        if isinstance(e, RuntimeError) and not isinstance(e, torch.OutOfMemoryError) \
                                and "out of memory" not in str(e).lower():
                            raise
                        elapsed = time.time() - t0
                        torch.cuda.empty_cache()
                        gold = str(s["answer"]).strip()
                        print(f"  [OOM] Config {cfg_name} sample {i} skipped (out of memory), "
                              f"continuing with next sample: {e}")
                        per_sample.append({"idx":i,"question":s["question"],"gold":gold,
                            "predicted":None,"raw_answer":None,"correct":False,"f1":0.0 if dataset_name != "gsm8k" else None,
                            "is_malformed":True,"numeric_grounding_failure":True,
                            "compressed_mb":0.0,"original_mb":0.0,
                            "compression_ratio":0.0,"latency_s":elapsed,"hop_stats":[],
                            "oom_skipped":True})
                        tot_lat += elapsed

                    if checkpoint_every and ((i + 1) % checkpoint_every == 0):
                        _update_running_summary(cfg_name, per_sample, correct)
                        _write_partial_file()

                n = len(samples)
                n_skipped = sum(1 for x in per_sample if x.get("skipped"))
                n_eff = n - n_skipped  # scored samples; == n unless a donor was unavailable
                f1_vals = [x["f1"] for x in per_sample if x.get("f1") is not None]
                summary = {"config":cfg_name,"accuracy":correct/n_eff if n_eff else 0,
                    "mean_compressed_mb":tot_comp/n_eff if n_eff else 0,
                    "mean_compression_ratio":tot_ratio/n_eff if n_eff else 0,
                    "mean_layers_transmitted":tot_layers/n_eff if n_eff else 0,
                    "mean_latency_seconds":tot_lat/n_eff if n_eff else 0,
                    "parse_failures":sum(1 for x in per_sample if x["predicted"] is None and not x.get("skipped")),
                    "malformed_output_rate":sum(1 for x in per_sample if x["is_malformed"])/n_eff if n_eff else 0,
                    "numeric_grounding_failures":sum(1 for x in per_sample if x.get("numeric_grounding_failure")),
                    "mean_f1": (sum(f1_vals)/len(f1_vals)) if f1_vals else None,
                    "n_correct":correct,"n_samples":n,
                    "n_skipped":n_skipped,"n_scored":n_eff,
                    "n_expected":n,
                    "status":"completed",
                    "protocol_switches_on": self.switches.enabled(),
                    **d3_hop_counts(per_sample)}
                all_results[cfg_name] = {"summary":summary,"per_sample":per_sample}
                _write_partial_file()
                self._delete_finished_pools(configs_to_run, partial_path, delete_pool_after_cell)
        except KeyboardInterrupt:
            print("\n[Evaluator] Interrupted. Saving partial progress...")
            _write_partial_file()
            print(f"[Evaluator] Checkpoint saved to {partial_path}")
            print(f"[Evaluator] Resume with: --resume --output_dir {out}")
            raise

        _write_skipped_file()
        if self.switches.report_d9:
            for cell in d9_report(all_results, len(samples))["cells"].values():
                print(format_cell(cell))
        self._print_table(all_results)
        # Provenance (model, dataset, dtype, attention backend, decoding
        # budgets, seeds, git commit, library versions) goes under a reserved
        # top-level "_run_metadata" key, added ONLY to this final file: the
        # in-memory all_results (and the partial checkpoint) stay pure
        # {config: {summary, per_sample}}, so _print_table/_save_csv/hop_data
        # and --resume are unaffected. Readers that address configs by name
        # (lakv.stats, scripts/paired_audit.py) never see the extra key.
        try:
            from lakv.run_metadata import collect_run_metadata
            run_md = collect_run_metadata(
                mode="experiment",
                model_name=getattr(getattr(self.model, "config", None), "_name_or_path", None),
                dataset=dataset_name,
                split="test" if dataset_name == "gsm8k" else "validation",
                n_samples=n_samples, configs=configs_to_run, arch=arch, greedy=greedy,
                profile_path=profile_path, audit_donor_seed=audit_donor_seed,
                audit_pool_size=AUDIT_MISMATCHED_POOL_SIZE if mismatched_bases else None,
                model=self.model,
                extra={"length_matched_pool_size": length_matched_pool_size,
                       "donor_pool_dir": str(donor_pool_dir) if donor_pool_dir else None,
                       "hide_seed": hide_seed, "dataset_provenance": dataset_provenance},
            )
        except Exception as e:  # provenance must never kill a finished run
            run_md = {"error": f"{type(e).__name__}: {e}"}
        with open(out/"experiment_results.json","w") as f:
            json.dump({"_run_metadata": run_md, **all_results}, f, indent=2, default=str)
        self._save_csv(all_results, out/"results_table.csv")
        hop_data = {c:[s["hop_stats"] for s in d["per_sample"]] for c,d in all_results.items()}
        with open(out/"per_hop_stats.json","w") as f:
            json.dump(hop_data, f, indent=2, default=str)
        print(f"\n[Evaluator] Results saved to {out}/")
        return all_results

    def run_sanity_check(self, profile_path, dataset=None, n_samples=3, arch: str = "legacy",
                         print_raw_outputs: bool = False, dataset_name: str = "gsm8k",
                         greedy: bool = False):
        if dataset is None:
            dataset = [{"question":"What is 15 + 27?","answer":"42"},
                {"question":"A train travels 60 miles in 2 hours. Speed in mph?","answer":"30"},
                {"question":"Apples cost $2 each. How much for 5?","answer":"10"}]
        samples = dataset[:n_samples]
        print(f"[Evaluator] {describe_switches(self.switches)}")
        for cfg_name in ("A","D"):
            preset = copy.deepcopy(PRESETS[cfg_name])
            preset.dataset = dataset_name
            preset.system_prompts = list(PROMPT_SETS[dataset_name])
            self._apply_arch(preset, arch)
            if preset.use_layer_selection or preset.compression_mode == "adaptive":
                preset.profile_path = profile_path
            if greedy:
                preset.generation_kwargs = dict(preset.generation_kwargs, do_sample=False)
            self._apply_protocol_switches(preset, arch)
            pipe = LAKVPipeline(self.model, self.tokenizer, preset, self.device)
            pipe.config.print_raw_outputs = print_raw_outputs
            print(f"\n{'='*60}\nSanity Check — Config {cfg_name}\n{'='*60}")
            for i,s in enumerate(samples):
                r = pipe.run(s["question"])
                pred, ok, f1 = score_sample(dataset_name, r.answer, s["answer"])
                print(f"  Q{i}: {s['question']}")
                print(f"  → answer: {r.answer[:200]}...")
                print(f"  → extracted: {pred}  |  gold: {s['answer']}  |  correct: {ok}"
                      + (f"  |  f1: {f1:.2f}" if f1 is not None else ""))
                if dataset_name == "gsm8k":
                    grounding_failed = not has_numeric_grounding(s["question"], r.answer)
                    print(f"  → numeric grounding: {'FAILED — check for misread/corruption' if grounding_failed else 'ok'}")
                print(f"  → KV: {r.total_compressed_mb:.2f} MB (ratio {r.overall_compression_ratio:.2f}x)\n")

    @staticmethod
    def _print_table(all_results):
        hdr = f"{'Config':<22}| {'Accuracy':>8} | {'KV/hop (MB)':>11} | {'Comp Ratio':>10} | {'Layers Sent':>11} | {'Latency(s)':>10}"
        print(f"\n{hdr}\n{'-'*len(hdr)}")
        for c, d in all_results.items():
            s = d["summary"]
            is_single = (c == "single_agent")
            comp_str = "      —   " if is_single else f"{s['mean_compressed_mb']:>8.2f} MB"
            ratio_str = "        — " if is_single else f"{s['mean_compression_ratio']:>8.2f}x"
            # n_layers_total varies by model (28 for Qwen2.5-7B, 32 for e.g.
            # Llama-3.1-8B) — read it from this config's own hop_stats rather
            # than hardcoding, so the table stays correct once a second model
            # is evaluated (see Phase 0b of the research-extensions plan).
            n_layers_total = None
            for sample in d.get("per_sample", []):
                hs = sample.get("hop_stats")
                if hs:
                    n_layers_total = hs[0].get("n_layers_total")
                    break
            total_str = f"{n_layers_total}" if n_layers_total is not None else "?"
            layer_str = "   —      " if is_single else f"{s['mean_layers_transmitted']:>5.0f}/{total_str:<6}"
            print(f"{c:<22}| {s['accuracy']*100:>7.1f}% | {comp_str} | "
                  f"{ratio_str} | {layer_str} | {s['mean_latency_seconds']:>8.1f}s")
            n = s.get("n_samples", 0)
            mean_f1 = s.get("mean_f1")
            if mean_f1 is not None:
                print(f"{'':<22}  mean F1: {mean_f1*100:.1f}%")
            gf = s.get("numeric_grounding_failures", 0)
            if n and mean_f1 is None:
                print(f"{'':<22}  numeric grounding: {gf}/{n} flagged ({gf/n*100:.1f}%)")

    @staticmethod
    def _save_csv(all_results, path):
        with open(path,"w",newline="") as f:
            w=csv.writer(f)
            w.writerow(["config","accuracy","mean_compressed_mb","mean_compression_ratio",
                "mean_layers_transmitted","mean_latency_seconds","parse_failures","malformed_output_rate",
                "numeric_grounding_failures","mean_f1","n_correct","n_samples"])
            for c,d in all_results.items():
                s=d["summary"]
                mean_f1 = s.get("mean_f1")
                w.writerow([c,f"{s['accuracy']:.4f}",f"{s['mean_compressed_mb']:.4f}",
                    f"{s['mean_compression_ratio']:.4f}",f"{s['mean_layers_transmitted']:.1f}",
                    f"{s['mean_latency_seconds']:.2f}",s["parse_failures"],f"{s['malformed_output_rate']:.4f}",
                    s.get("numeric_grounding_failures", 0),
                    f"{mean_f1:.4f}" if mean_f1 is not None else "",
                    s["n_correct"],s["n_samples"]])
