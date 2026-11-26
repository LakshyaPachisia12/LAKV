"""Per-example check: did the receiver use the relayed cache, or its own knowledge?

Motivation (2026-11-25): in the default LAKV chain every receiver also sees the
question AND passages in its own prompt (PipelineConfig.receiver_sees_passages
=True), so a correct answer does not show the relayed cache was used -- `A`
(56%) is no better than `single_agent` (57%). Accuracy alone can't separate
"the cache helped" from "the receiver would have got it anyway".

For the last agent (the one that produces the answer), with
PipelineConfig.measure_cache_reliance=True, LAKVPipeline records:

  answer_no_cache        the answer the SAME receiver gives with the relayed
                         cache removed (own prompt + own weights only). Paired
                         with the real answer, every example falls in one of
                         four categories (reliance_category): cache_helped,
                         cache_hurt, both_right, both_wrong.
  logprob_with_cache     mean per-token log-prob of the produced answer with
  logprob_without_cache  / without the cache (teacher-forced). The gain says
  logprob_gain           how much the cache made THIS answer more likely, even
                         when the final answer string doesn't change.
  attn_mass_on_cache     fraction of the receiver's attention (answer tokens,
  attn_mass_per_layer    averaged over heads) that lands on relayed-cache
                         positions -- where the receiver is "looking".

What each signal can and cannot show:
  - answer_no_cache / category is the causal one (an intervention: remove the
    cache, keep everything else fixed).
  - logprob_gain is causal too, but on a fixed answer string.
  - attention mass is descriptive only: attending to a position is not the
    same as using it (cf. "attention is not explanation"); zero keys can also
    soak up attention without carrying anything (measured 2026-11-25).

Pure helpers here are torch-only and CPU-testable; the model-dependent part
lives in LAKVPipeline._measure_cache_reliance.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch

CATEGORIES = ("cache_helped", "cache_hurt", "both_right", "both_wrong")


@dataclass
class CacheReliance:
    answer_no_cache: str
    logprob_with_cache: Optional[float] = None
    logprob_without_cache: Optional[float] = None
    logprob_gain: Optional[float] = None
    attn_mass_on_cache: Optional[float] = None
    attn_mass_per_layer: Optional[List[float]] = field(default=None)
    cache_len: int = 0
    prompt_len: int = 0
    n_answer_tokens: int = 0


def mean_token_logprob(logits: torch.Tensor, target_ids: torch.Tensor) -> float:
    """Mean log p(target_t | prefix) given logits[t] that PREDICT target_ids[t].

    logits: [T, V] (already aligned: row t is the distribution for target t).
    target_ids: [T].
    """
    if logits.dim() != 2 or target_ids.dim() != 1 or logits.shape[0] != target_ids.shape[0]:
        raise ValueError(f"shape mismatch: logits {tuple(logits.shape)}, targets {tuple(target_ids.shape)}")
    if target_ids.numel() == 0:
        raise ValueError("empty target")
    logp = torch.log_softmax(logits.float(), dim=-1)
    return logp.gather(1, target_ids.view(-1, 1).to(logp.device)).mean().item()


def attention_mass_on_prefix(
    attentions: Sequence[torch.Tensor], prefix_len: int
) -> Tuple[float, List[float]]:
    """Fraction of attention that lands on key positions [0, prefix_len).

    attentions: one tensor per layer, shape [batch=1, heads, n_queries, n_keys]
    (rows are probability distributions over keys). Averages over heads and
    query rows within a layer, then over layers.
    """
    per_layer = []
    for a in attentions:
        if a is None:
            continue
        a = a.float()
        if prefix_len > a.shape[-1]:
            raise ValueError(f"prefix_len {prefix_len} > n_keys {a.shape[-1]}")
        per_layer.append(a[..., :prefix_len].sum(-1).mean().item())
    if not per_layer:
        raise ValueError("no attention tensors")
    return sum(per_layer) / len(per_layer), per_layer


def reliance_category(correct_with_cache: bool, correct_without_cache: bool) -> str:
    if correct_with_cache and not correct_without_cache:
        return "cache_helped"
    if correct_without_cache and not correct_with_cache:
        return "cache_hurt"
    return "both_right" if correct_with_cache else "both_wrong"


def summarize_reliance(per_sample: List[dict]) -> Optional[Dict]:
    """Aggregate the per-sample reliance fields written by the evaluator.

    Returns None if no sample carries reliance data. McNemar on the paired
    (with-cache, without-cache) correctness is included so "the cache helps"
    is a tested claim, not a read of two accuracies.
    """
    recs = [x for x in per_sample if x.get("reliance_category")]
    if not recs:
        return None
    n = len(recs)
    counts = {c: sum(1 for x in recs if x["reliance_category"] == c) for c in CATEGORIES}

    def _mean(key):
        vals = [x[key] for x in recs if x.get(key) is not None]
        return (sum(vals) / len(vals)) if vals else None

    out = {
        "n": n,
        "counts": counts,
        "acc_with_cache": (counts["cache_helped"] + counts["both_right"]) / n,
        "acc_without_cache": (counts["cache_hurt"] + counts["both_right"]) / n,
        "answer_changed_rate": sum(1 for x in recs if x.get("answer_changed")) / n,
        "mean_logprob_gain": _mean("cache_logprob_gain"),
        "mean_attn_mass_on_cache": _mean("cache_attn_mass"),
    }
    out["mcnemar_p"] = exact_mcnemar_p(counts["cache_helped"], counts["cache_hurt"])
    return out


def exact_mcnemar_p(n_helped: int, n_hurt: int) -> float:
    """Exact two-sided McNemar p-value from the two discordant counts
    (same exact-binomial form as lakv.stats.mcnemar_test)."""
    n_disc = n_helped + n_hurt
    if n_disc == 0:
        return 1.0
    from scipy.stats import binomtest
    return float(binomtest(min(n_helped, n_hurt), n_disc, 0.5, alternative="two-sided").pvalue)
