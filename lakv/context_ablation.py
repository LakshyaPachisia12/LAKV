"""ACL experiment C (docs/reassessment/RESULTS_LOG.md R-038): how much of the sub-call's CONTEXT must travel with its answer?

Delegation arms so far (lakv/rlm_repl_kv.py): `real` splices the sub-call's answer region only; `real_prefix` splices its whole
cache (prompt + gold passages + answer); `real_context` (N5a) splices the prompt region without the answer. The answer tokens'
keys and values were computed while attending to the whole context, so `real` may already carry what the context told them.
Two arms sit between `real` and `real_prefix`:
  real_sinks_only   the first SINK_TOKENS (8) tokens of the sub-call's cache + the answer region
  real_top10_ctx    those 8 tokens + the 10% of the sub-call's PROMPT tokens that the answer tokens attend to most + the answer region
"Top 10%" is ceil(0.10 * prompt_len) tokens chosen among prompt positions >= SINK_TOKENS, scored by the attention the answer
tokens pay to each prompt token (mean over every layer, head and answer position; eager attention, one extra forward pass
over the sub-call's own tokens). Ties are broken by position (earlier first), so the choice is deterministic.

Positions: the kept tokens are re-based contiguously at the root's current length, in their original order, exactly as the
answer-only splice already re-bases the answer region. Every kept key therefore gets its own RoPE shift
(new position - old position), which differs between the sinks, the selected context and the answer.
"""
import math
import random
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence

import torch

SINK_TOKENS = 8
TOP_CTX_FRAC = 0.10
# "top10" is the delegation arm's name (frac 0.10). "top" and "random" are the same selection with any frac (Wave A,
# lakv/fanin_prune.py): "random" keeps as many context tokens as "top" would, drawn uniformly with `seed`.
MODES = ("sinks", "top10", "top", "random")


def select_positions(prompt_len: int, total_len: int, mode: str, scores: Optional[Sequence[float]] = None,
                     n_sink: int = SINK_TOKENS, frac: float = TOP_CTX_FRAC, seed: Optional[int] = None) -> List[int]:
    """Sorted positions of the sub-call's cache to splice: sinks (+ top context) + the whole answer region."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if not 0 < prompt_len <= total_len:
        raise ValueError(f"need 0 < prompt_len <= total_len, got {prompt_len}, {total_len}")
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"frac must be in (0, 1], got {frac}")
    sinks = list(range(min(n_sink, prompt_len)))
    chosen: List[int] = []
    if mode != "sinks":
        candidates = list(range(len(sinks), prompt_len))
        n_top = min(len(candidates), math.ceil(frac * prompt_len))
        if mode == "random":
            if seed is None:
                raise ValueError("random needs a seed")
            chosen = sorted(random.Random(seed).sample(candidates, n_top))
        else:
            if scores is None or len(scores) < prompt_len:
                raise ValueError(f"{mode} needs one attention score per prompt position")
            ranked = sorted(candidates, key=lambda j: (-float(scores[j]), j))
            chosen = sorted(ranked[:n_top])
    return sinks + chosen + list(range(prompt_len, total_len))


def rope_shift_k_per_token(k: torch.Tensor, shifts: torch.Tensor, theta: float) -> torch.Tensor:
    """Shift each position's key by its own amount: k is [batch, heads, n, dim] (already rotated), shifts is [n] ints.

    Rotating an already-rotated key by delta equals rotating the original by position + delta (same primitive as
    AnchorTable._rope_shift_k, with one delta per position instead of one for the whole tensor)."""
    d = k.shape[-1]
    if d % 2 != 0 or not bool((shifts != 0).any()):
        return k
    half = d // 2
    if torch.is_tensor(theta):   # llama3 RoPE: the model's own inverse frequencies (RecursiveKVPipeline._get_rope_theta)
        inv_freq = theta.to(device=k.device, dtype=torch.float32)
    else:
        inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=k.device, dtype=torch.float32) / half))
    angle = shifts.to(device=k.device, dtype=torch.float32).view(-1, 1) * inv_freq.view(1, -1)   # [n, half]
    cos, sin = torch.cos(angle).view(1, 1, -1, half), torch.sin(angle).view(1, 1, -1, half)
    kf = k.float()
    x1, x2 = kf[..., :half], kf[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(k.dtype)


def splice_selected_child_kv(root_kv: tuple, child_kv: tuple, keep: Sequence[int], theta: float) -> tuple:
    """Append the child's cache positions `keep` (sorted) to the root's cache, re-based contiguously at the root's length."""
    keep = list(keep)
    if keep != sorted(set(keep)):
        raise ValueError("keep must be sorted and free of duplicates")
    root_len = int(root_kv[0][0].shape[2])
    idx = torch.tensor(keep, dtype=torch.long, device=child_kv[0][0].device)
    shifts = (root_len + torch.arange(len(keep), device=idx.device)) - idx
    layers = []
    for (rk, rv), (ck, cv) in zip(root_kv, child_kv):
        ck_kept = rope_shift_k_per_token(ck.index_select(2, idx), shifts, theta)
        layers.append((torch.cat([rk, ck_kept], dim=2), torch.cat([rv, cv.index_select(2, idx)], dim=2)))
    return tuple(layers)


@contextmanager
def eager_attention(model):
    """Run the block with eager attention (needed for output_attentions), restoring the previous implementation."""
    previous = model.config._attn_implementation
    if previous == "eager":
        yield
        return
    model.set_attn_implementation("eager")
    if model.config._attn_implementation != "eager":
        raise RuntimeError("could not switch the model to eager attention")
    try:
        yield
    finally:
        model.set_attn_implementation(previous)
        if model.config._attn_implementation != previous:
            raise RuntimeError(f"could not restore attention implementation {previous!r}")


@torch.no_grad()
def answer_to_context_scores(model, token_ids: Sequence[int], prompt_len: int, device) -> torch.Tensor:
    """Attention the answer tokens pay to each prompt position: mean over layers, heads and answer query positions.

    token_ids is the sub-call's own sequence (prompt, then the answer tokens that are in its cache). Returns [prompt_len]."""
    total = len(token_ids)
    if not 0 < prompt_len < total:
        raise ValueError(f"need an answer region after the prompt, got prompt_len={prompt_len}, total={total}")
    ids = torch.tensor([list(token_ids)], dtype=torch.long, device=device)
    with eager_attention(model):
        out = model(input_ids=ids, output_attentions=True, use_cache=False)
    acc = torch.zeros(prompt_len, dtype=torch.float32, device=device)
    for layer_attn in out.attentions:                       # [1, heads, total, total]
        acc += layer_attn[0, :, prompt_len:total, :prompt_len].float().mean(dim=(0, 1))
    return (acc / len(out.attentions)).cpu()


def splice_counts(prompt_len: int, total_len: int, keep: Sequence[int]) -> Dict[str, int]:
    """What one splice relays, in cache tokens (every layer holds the same number of positions)."""
    keep = list(keep)
    answer = sum(1 for j in keep if j >= prompt_len)
    return {"prompt_len": prompt_len, "child_cache_len": total_len, "context_kept": len(keep) - answer,
            "answer_kept": answer, "relayed_tokens": len(keep)}
