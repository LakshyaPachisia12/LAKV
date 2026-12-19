"""Experiment 1 (novelty wave, RESULTS_LOG R-094): decompose the K >= 3 fan-in gap between the content-matched text
(fanin_text_ids) and the best cache merge (merge_right_aligned) into single-factor steps.

Every arm here reads the SAME token stream as fanin_text_ids (each saved child's prompt, generated tokens and stop
token, then the aggregator's prompt) in ONE forward pass. Only two things vary:

  positions   "contiguous": slot i has RoPE position i (what fanin_text_ids and merge_concat use).
              "right_aligned": child c's slots get positions T-L_c .. T-1 (T = sum of the children's lengths), the
              positions merge_right_aligned gives them; the aggregator's prompt follows at T.
  attention   which earlier slots each child slot may attend to:
              - block-diagonal: only its own child's earlier slots. Each child is then encoded exactly as if it had
                run alone (RoPE scores depend only on position differences), which is what a separately built cache
                is. So block-diagonal + contiguous == merge_concat and block-diagonal + right_aligned ==
                merge_right_aligned, in exact arithmetic. These two arms are the GATES of the joint path.
              - shared_sink s: as block-diagonal, and child c >= 1 may also attend to the stream's first s slots
                (child 0's first tokens). One attention sink for the whole stream instead of one per child, with no
                cross-child content.
              - hide_child_sinks h: the aggregator (its prompt and every generated token) may not attend to the
                first h slots of children 1..K-1. Children are encoded as in block-diagonal. This removes the extra
                sinks from what the aggregator reads, not from how the children were encoded.
                            - full_context: children attend causally over the whole stream. With contiguous positions this is
                fanin_text_ids itself (gate: fanin_joint_ctx must reproduce it); with right-aligned positions it is a
                diagnostic (a later child reads earlier children's tokens that sit at later positions).

The gap telescopes exactly along two paths (each step changes one factor), because it is path-dependent:

  X, context first:  text_ids - right_aligned =  (text_ids      - joint_sink4)   cross-child context (one shared sink kept)
                                               + (joint_sink4   - joint_concat)  one shared sink instead of K sinks
                                               + (joint_concat  - joint_ra)      position layout (negative: right-aligned is better)
                                               + (joint_ra      - right_aligned) joint pass vs rebuilt caches (a gate, ~0)
  Y, positions first: text_ids - right_aligned = (text_ids      - joint_ra_ctx)  position layout, with context
                                               + (joint_ra_ctx  - joint_ra)      cross-child context, under right-aligned positions
                                               + (joint_ra      - right_aligned) the same gate

The context step is read as the cause only if it is large on BOTH paths (RESULTS_LOG R-094).

Pure torch, no model: the pipeline calls joint_layout() and stream_attention_override() (lakv/recursive_pipeline.py
run_from_stream_joint).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterator, List, Sequence, Tuple

import torch

POSITION_SCHEMES = ("contiguous", "right_aligned")


@dataclass(frozen=True)
class JointLayout:
    positions: str = "contiguous"
    shared_sink: int = 0         # child c >= 1 also attends to the stream's first `shared_sink` slots
    hide_child_sinks: int = 0    # the aggregator does not attend to the first `hide_child_sinks` slots of children 1..K-1
    full_context: bool = False   # children attend causally over the WHOLE stream (cross-child context, as in text)

    def __post_init__(self):
        if self.positions not in POSITION_SCHEMES:
            raise ValueError(f"positions must be one of {POSITION_SCHEMES}, got {self.positions!r}")
        if self.shared_sink < 0 or self.hide_child_sinks < 0:
            raise ValueError("shared_sink and hide_child_sinks must be >= 0")
        if self.shared_sink and self.positions != "contiguous":
            # with right-aligned positions a later child's slots can sit at positions before the shared sink's
            raise ValueError("shared_sink is defined for contiguous positions only")
        if self.full_context and (self.shared_sink or self.hide_child_sinks):
            raise ValueError("full_context already lets every child attend to everything; do not combine it with sink options")


# arm name -> layout (harness/fanin_arms.py JOINT_ARMS uses these names)
JOINT_LAYOUTS: Dict[str, JointLayout] = {
    "fanin_joint_ctx": JointLayout("contiguous", full_context=True),          # == fanin_text_ids (a gate of this path)
    "fanin_joint_ra_ctx": JointLayout("right_aligned", full_context=True),    # cross-child context under right-aligned positions
    "fanin_joint_concat": JointLayout("contiguous"),
    "fanin_joint_ra": JointLayout("right_aligned"),
    "fanin_joint_sink4": JointLayout("contiguous", shared_sink=4),
    "fanin_joint_ra_nosink4": JointLayout("right_aligned", hide_child_sinks=4),
    "fanin_joint_ra_nosink1": JointLayout("right_aligned", hide_child_sinks=1),
}


def child_bounds(lengths: Sequence[int]) -> List[Tuple[int, int]]:
    """[start, end) slot range of each child in the stream."""
    bounds, start = [], 0
    for length in lengths:
        if length <= 0:
            raise ValueError(f"every child needs at least one slot, got lengths {list(lengths)}")
        bounds.append((start, start + length))
        start += length
    return bounds


def hidden_slots(lengths: Sequence[int], hide: int) -> List[Tuple[int, int]]:
    """The [start, end) slot spans the aggregator may not attend to: the first `hide` slots of children 1..K-1."""
    if hide <= 0:
        return []
    return [(s, min(s + hide, e)) for s, e in child_bounds(lengths)[1:]]


def joint_position_ids(lengths: Sequence[int], prompt_len: int, positions: str) -> torch.Tensor:
    """RoPE positions of every slot: the children's, then the aggregator prompt's at T .. T+prompt_len-1. Shape [N]."""
    total = sum(lengths)
    if positions == "contiguous":
        child_pos = list(range(total))
    elif positions == "right_aligned":
        child_pos = []
        for length in lengths:
            child_pos.extend(range(total - length, total))
    else:
        raise ValueError(f"unknown positions {positions!r}")
    return torch.tensor(child_pos + list(range(total, total + prompt_len)), dtype=torch.long)


def joint_allowed(lengths: Sequence[int], prompt_len: int, layout: JointLayout) -> torch.Tensor:
    """Bool [N, N], True where query slot q may attend to key slot k (N = sum(lengths) + prompt_len).

    Child slots: causal within their own child, plus the shared sink for children >= 1. Aggregator prompt slots:
    causal over the whole stream, minus the hidden child-sink spans."""
    total = sum(lengths)
    n = total + prompt_len
    idx = torch.arange(n)
    causal = idx[None, :] <= idx[:, None]
    allowed = torch.zeros(n, n, dtype=torch.bool)
    for c, (s, e) in enumerate(child_bounds(lengths)):
        allowed[s:e, s:e] = causal[s:e, s:e]
        if c >= 1 and layout.shared_sink:
            sink = min(layout.shared_sink, lengths[0])
            allowed[s:e, :sink] = True
    if layout.full_context:
        allowed[:total, :total] = causal[:total, :total]
    allowed[total:, :] = causal[total:, :]
    for s, e in hidden_slots(lengths, layout.hide_child_sinks):
        allowed[total:, s:e] = False
    return allowed


def additive_mask(allowed: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """[1, 1, N, N] additive float mask (0 where allowed, dtype min elsewhere): accepted by both eager and sdpa."""
    mask = torch.zeros(allowed.shape, dtype=dtype)
    mask = mask.masked_fill(~allowed, torch.finfo(dtype).min)
    return mask[None, None]


def _attention_modules(model) -> Dict[int, torch.nn.Module]:
    mods = {}
    for m in model.modules():
        if hasattr(m, "layer_idx") and hasattr(m, "q_proj") and hasattr(m, "o_proj"):
            mods[int(m.layer_idx)] = m
    if not mods:
        raise ValueError("no attention modules with layer_idx/q_proj/o_proj found")
    return mods


@contextmanager
def stream_attention_override(model, allowed: torch.Tensor, hidden: Sequence[Tuple[int, int]]) -> Iterator[dict]:
    """Within the block, every attention layer:
    - on the prefill of the whole stream (no cached keys, query length N): uses `allowed` as its mask;
    - on every later forward (decode steps after the stream): attends causally to everything except the `hidden`
      slot spans.
    Yields a dict counting the forwards of each kind per layer 0 (the tests check the hook fired)."""
    from lakv.span_mask import build_span_mask

    n = int(allowed.shape[0])
    mods = _attention_modules(model)
    counts = {"prefill": 0, "decode": 0}
    handles = []

    def make_hook(layer_idx):
        def hook(module, args, kwargs):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            if hs is None:
                raise RuntimeError("stream_attention_override: cannot find hidden_states")
            pkv = kwargs.get("past_key_values")
            past_len = int(pkv.get_seq_length(layer_idx)) if pkv is not None else 0
            q_len = int(hs.shape[1])
            if past_len == 0 and q_len == n:
                kwargs["attention_mask"] = additive_mask(allowed, hs.dtype).to(hs.device).expand(hs.shape[0], 1, n, n)
                if layer_idx == 0:
                    counts["prefill"] += 1
            elif past_len == 0:
                raise RuntimeError(f"stream_attention_override: a fresh forward of {q_len} tokens, expected {n}")
            else:
                m = kwargs.get("attention_mask")
                for s, e in hidden:
                    m = build_span_mask(m, q_len=q_len, past_len=past_len, span=(s, e), batch=hs.shape[0],
                                        dtype=hs.dtype, device=hs.device)
                kwargs["attention_mask"] = m
                if layer_idx == 0:
                    counts["decode"] += 1
            return args, kwargs
        return hook

    try:
        for layer_idx, module in mods.items():
            handles.append(module.register_forward_pre_hook(make_hook(layer_idx), with_kwargs=True))
        yield counts
    finally:
        for h in handles:
            h.remove()
