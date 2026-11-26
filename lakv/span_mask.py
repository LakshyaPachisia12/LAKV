"""Per-layer masking of a relayed KV span ("mask, don't zero").

Why this exists (docs/reassessment, 2026-11-25): a dropped layer that is
refilled with zero K/V does not "carry nothing". A zero key gets logit
q.0 = 0, which still enters the softmax denominator, so the zero block
absorbs attention mass (38-65% in the Phase 0 CPU probe on Qwen2.5-1.5B).
Masking the span instead removes it from that layer's softmax entirely:
the layer behaves as if the relayed tokens were not there, while every
other layer still sees them, and positions are unchanged.

Mechanism: a forward pre-hook on each selected attention module rewrites
its `attention_mask` kwarg. It works for sdpa and eager (both accept a
boolean or additive 4D mask) and needs no change to the attention
registry or to the cache. When the model passes attention_mask=None (sdpa
may skip building an all-ones causal mask), the hook builds the causal
mask itself.

Positions in the span are KEY positions in the cache (0 = first cached
slot), not RoPE positions, so a position offset elsewhere does not move the
span.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional, Tuple

import torch

Span = Tuple[int, int]  # [start, end) key-slot indices


def build_span_mask(existing: Optional[torch.Tensor], q_len: int, past_len: int,
                    span: Span, batch: int, dtype: torch.dtype,
                    device: torch.device, bias: float = float("-inf")) -> torch.Tensor:
    """Return a 4D attention mask (batch, 1, q_len, past_len + q_len) that
    is the existing mask (or plain causal if None) with key slots in `span`
    blocked for every query.

    Boolean masks stay boolean (True = attend). Additive (float) masks get
    the dtype minimum added at blocked slots.

    bias: -inf (default) blocks the span. A finite value instead ADDS `bias`
    to the pre-softmax logits of the span's (causally visible) slots, i.e.
    multiplies their unnormalised attention by exp(bias): < 0 down-weights
    the relay, > 0 up-weights it (a PASTA-style steer, Zhang et al. ICLR'24,
    applied to a relayed cache). The result is then an additive float mask.
    """
    k_len = past_len + q_len
    s, e = max(0, span[0]), min(k_len, span[1])
    k_idx = torch.arange(k_len, device=device)
    in_span = (k_idx >= s) & (k_idx < e)                      # (k,)

    if bias != float("-inf"):
        neg = torch.finfo(dtype).min
        if existing is None:
            q_abs = past_len + torch.arange(q_len, device=device)
            allowed = (k_idx[None, :] <= q_abs[:, None])[None, None]
            add = torch.zeros(allowed.shape, dtype=dtype, device=device).masked_fill(~allowed, neg)
        elif existing.dtype == torch.bool:
            add = torch.zeros(existing.shape, dtype=dtype, device=device).masked_fill(~existing, neg)
        else:
            add = existing.to(dtype)
        if add.dim() != 4 or add.shape[-1] != k_len:
            raise ValueError(f"unexpected attention_mask shape {tuple(add.shape)}")
        visible = add > neg / 2
        add = torch.where(visible & in_span[None, None, None, :], add + bias, add)
        return add.expand(batch, 1, q_len, k_len) if add.shape[0] == 1 else add

    blocked = in_span
    if existing is None:
        q_abs = past_len + torch.arange(q_len, device=device)
        allowed = k_idx[None, :] <= q_abs[:, None]            # causal (q, k)
        allowed = allowed & ~blocked[None, :]
        return allowed[None, None].expand(batch, 1, q_len, k_len)

    if existing.dim() != 4 or existing.shape[-1] != k_len:
        raise ValueError(f"unexpected attention_mask shape {tuple(existing.shape)} "
                         f"for q_len={q_len}, k_len={k_len}")
    if existing.dtype == torch.bool:
        return existing & ~blocked[None, None, None, :]
    neg = torch.finfo(existing.dtype).min
    return existing.masked_fill(blocked[None, None, None, :], neg)


def _attention_modules(model) -> Dict[int, torch.nn.Module]:
    """layer_idx -> self-attention module (Qwen2/Qwen3/Mistral/Llama style)."""
    mods = {}
    for m in model.modules():
        if hasattr(m, "layer_idx") and hasattr(m, "q_proj") and hasattr(m, "o_proj"):
            mods[int(m.layer_idx)] = m
    return mods


def _normalise_spec(spec) -> List[Tuple[int, int, float]]:
    """(s, e) | (s, e, bias) | list of those  ->  [(s, e, bias), ...]."""
    if isinstance(spec, tuple) and len(spec) in (2, 3) and all(
            isinstance(x, (int, float)) for x in spec):
        spec = [spec]
    out = []
    for item in spec:
        if len(item) == 2:
            out.append((int(item[0]), int(item[1]), float("-inf")))
        elif len(item) == 3:
            out.append((int(item[0]), int(item[1]), float(item[2])))
        else:
            raise ValueError(f"bad span spec {item!r}")
    return out


@contextmanager
def relay_span_mask(model, layer_spans: Optional[Dict[int, object]]) -> Iterator[None]:
    """Within the block, attention layer L ignores key slots layer_spans[L].

    layer_spans[L] is a span (start, end), a (start, end, bias) triple, or a
    list of those (applied in order). bias defaults to -inf (masked); a
    finite bias re-weights the span instead (see build_span_mask).
    No-op when layer_spans is empty/None. Hooks are always removed on exit.
    """
    if not layer_spans:
        yield
        return
    mods = _attention_modules(model)
    missing = sorted(set(layer_spans) - set(mods))
    if missing:
        raise ValueError(f"no attention module for layers {missing}")

    handles = []

    def make_hook(layer_idx: int, spec):
        specs = _normalise_spec(spec)

        def hook(module, args, kwargs):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            if hs is None:
                raise RuntimeError("relay_span_mask: cannot find hidden_states")
            pkv = kwargs.get("past_key_values")
            past_len = 0
            if pkv is not None:
                past_len = int(pkv.get_seq_length(layer_idx))
            m = kwargs.get("attention_mask")
            for s, e, b in specs:
                m = build_span_mask(
                    m, q_len=hs.shape[1], past_len=past_len, span=(s, e),
                    batch=hs.shape[0], dtype=hs.dtype, device=hs.device, bias=b)
            kwargs["attention_mask"] = m
            return args, kwargs
        return hook

    try:
        for layer_idx, span in layer_spans.items():
            handles.append(mods[layer_idx].register_forward_pre_hook(
                make_hook(layer_idx, span), with_kwargs=True))
        yield
    finally:
        for h in handles:
            h.remove()
