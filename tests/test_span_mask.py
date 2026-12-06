"""Ported from feat/mask-relay tests/test_span_mask.py: the module-level tests only (mask construction and
forward-level semantics on a tiny random Qwen2). The pipeline-wiring tests stay on feat/mask-relay, where C_mask lives."""

import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lakv.span_mask import build_span_mask, relay_span_mask, _attention_modules


# ─── mask construction ────────────────────────────────────────────────────────

def test_build_span_mask_from_none_is_causal_minus_span():
    m = build_span_mask(None, q_len=2, past_len=3, span=(0, 2), batch=1,
                        dtype=torch.float32, device=torch.device("cpu"))
    assert m.shape == (1, 1, 2, 5) and m.dtype == torch.bool
    # query 0 sits at absolute pos 3 -> sees keys 0..3 minus span {0,1}
    assert m[0, 0, 0].tolist() == [False, False, True, True, False]
    assert m[0, 0, 1].tolist() == [False, False, True, True, True]


def test_build_span_mask_bool_and_float_existing():
    k_len = 5
    allowed = torch.ones(1, 1, 1, k_len, dtype=torch.bool)
    out = build_span_mask(allowed, q_len=1, past_len=4, span=(1, 3), batch=1,
                          dtype=torch.float32, device=torch.device("cpu"))
    assert out[0, 0, 0].tolist() == [True, False, False, True, True]
    add = torch.zeros(1, 1, 1, k_len)
    out = build_span_mask(add, q_len=1, past_len=4, span=(1, 3), batch=1,
                          dtype=torch.float32, device=torch.device("cpu"))
    assert out[0, 0, 0, 0] == 0 and out[0, 0, 0, 1] == torch.finfo(torch.float32).min
    with pytest.raises(ValueError):
        build_span_mask(torch.zeros(1, 1, 1, 9), q_len=1, past_len=4, span=(0, 1), batch=1,
                        dtype=torch.float32, device=torch.device("cpu"))


# ─── forward-level semantics on a tiny model ─────────────────────────────────

def _tiny_model(attn="sdpa", n_layers=3):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=n_layers,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      attn_implementation=attn)
    return Qwen2ForCausalLM(cfg).eval()


def _prefix_cache(model, ids):
    with torch.no_grad():
        return model(input_ids=ids, use_cache=True).past_key_values


def _cache_from_tuple(kv):
    from lakv.pipeline import LAKVPipeline
    return LAKVPipeline._to_dynamic_cache(kv)


def _tuple(cache):
    from lakv.pipeline import LAKVPipeline
    return LAKVPipeline._to_tuple(cache)


def _logits_with_cache(model, kv_tuple, x, layer_spans):
    L = kv_tuple[0][0].shape[2]
    pos = torch.arange(L, L + x.shape[1])[None]
    with torch.no_grad(), relay_span_mask(model, layer_spans):
        return model(input_ids=x, past_key_values=_cache_from_tuple(kv_tuple),
                     position_ids=pos, use_cache=True).logits


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_all_layers_masked_equals_no_cache_at_same_positions(attn):
    """Masking the whole relayed span in every layer == running the receiver
    with no cache, at the same (shifted) positions. This is what makes
    "masked" a clean geometry-preserving no-content control."""
    model = _tiny_model(attn)
    prefix = torch.randint(0, 97, (1, 9))
    x = torch.randint(0, 97, (1, 5))
    kv = _tuple(_prefix_cache(model, prefix))
    L = 9
    spans = {i: (0, L) for i in range(3)}
    masked = _logits_with_cache(model, kv, x, spans)
    with torch.no_grad():
        ref = model(input_ids=x, position_ids=torch.arange(L, L + 5)[None]).logits
    assert torch.allclose(masked, ref, atol=1e-5)


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_masked_layers_are_invariant_to_cache_contents(attn):
    model = _tiny_model(attn)
    x = torch.randint(0, 97, (1, 4))
    real = _tuple(_prefix_cache(model, torch.randint(0, 97, (1, 8))))
    zeros = tuple((torch.zeros_like(k), torch.zeros_like(v)) for k, v in real)
    noise = tuple((torch.randn_like(k) * 5, torch.randn_like(v) * 5) for k, v in real)
    # only layer 1 masked: changing layer 1's contents must not matter ...
    spans = {1: (0, 8)}
    swap1 = tuple(noise[i] if i == 1 else real[i] for i in range(3))
    a = _logits_with_cache(model, real, x, spans)
    b = _logits_with_cache(model, swap1, x, spans)
    assert torch.allclose(a, b, atol=1e-5)
    # ... but changing an UNmasked layer's contents must
    swap0 = tuple(noise[0] if i == 0 else real[i] for i in range(3))
    c = _logits_with_cache(model, swap0, x, spans)
    assert not torch.allclose(a, c, atol=1e-3)
    # all layers masked: real / zeros / noise identical
    allm = {i: (0, 8) for i in range(3)}
    r, z, n = (_logits_with_cache(model, kv, x, allm) for kv in (real, zeros, noise))
    assert torch.allclose(r, z, atol=1e-5) and torch.allclose(r, n, atol=1e-5)


def test_zero_slots_are_not_neutral_but_masked_slots_are():
    """The motivating fact: unmasked zero K/V slots change the output
    (they enter the softmax), masked ones do not."""
    model = _tiny_model()
    x = torch.randint(0, 97, (1, 4))
    real = _tuple(_prefix_cache(model, torch.randint(0, 97, (1, 6))))
    pad = 5
    padded = tuple((torch.cat([k, torch.zeros(1, k.shape[1], pad, k.shape[3])], 2),
                    torch.cat([v, torch.zeros(1, v.shape[1], pad, v.shape[3])], 2)) for k, v in real)
    zero_block = {i: (6, 6 + pad) for i in range(3)}
    unmasked = _logits_with_cache(model, padded, x, {})
    masked = _logits_with_cache(model, padded, x, zero_block)
    # reference: real cache, receiver at the same shifted positions (pos gap only)
    with torch.no_grad():
        ref = model(input_ids=x, past_key_values=_cache_from_tuple(real),
                    position_ids=torch.arange(6 + pad, 6 + pad + 4)[None]).logits
    assert torch.allclose(masked, ref, atol=1e-5)
    assert not torch.allclose(unmasked, ref, atol=1e-3)


def test_hooks_removed_on_exit_and_on_error():
    model = _tiny_model()
    mods = _attention_modules(model)
    with relay_span_mask(model, {0: (0, 1)}):
        assert len(mods[0]._forward_pre_hooks) == 1
    assert len(mods[0]._forward_pre_hooks) == 0
    with pytest.raises(RuntimeError):
        with relay_span_mask(model, {0: (0, 1)}):
            raise RuntimeError("boom")
    assert len(mods[0]._forward_pre_hooks) == 0
    with pytest.raises(ValueError):
        with relay_span_mask(model, {7: (0, 1)}):
            pass


def test_generate_path_with_hook_matches_manual_greedy():
    """model.generate() with an injected cache and the hook active gives the
    same greedy tokens as a manual per-token loop with the hook active."""
    model = _tiny_model()
    prefix = torch.randint(0, 97, (1, 7))
    x = torch.randint(0, 97, (1, 3))
    kv = _tuple(_prefix_cache(model, prefix))
    spans = {0: (0, 7), 2: (0, 7)}
    with torch.no_grad(), relay_span_mask(model, spans):
        cache = _cache_from_tuple(kv)
        ids = x
        out = []
        logits = model(input_ids=ids, past_key_values=cache,
                       position_ids=torch.arange(7, 10)[None], use_cache=True).logits
        for t in range(4):
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            out.append(int(nxt))
            logits = model(input_ids=nxt, past_key_values=cache,
                           position_ids=torch.tensor([[10 + t]]), use_cache=True).logits
        gen = model.generate(input_ids=torch.cat([prefix, x], 1),
                             past_key_values=_cache_from_tuple(kv),
                             attention_mask=torch.ones(1, 10, dtype=torch.long),
                             max_new_tokens=4, do_sample=False, pad_token_id=0)
    assert gen[0, 10:].tolist() == out


# ─── pipeline wiring ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_bias_zero_is_identity_and_large_negative_approaches_mask(attn):
    model = _tiny_model(attn)
    x = torch.randint(0, 97, (1, 4))
    kv = _tuple(_prefix_cache(model, torch.randint(0, 97, (1, 8))))
    plain = _logits_with_cache(model, kv, x, {})
    zero_b = _logits_with_cache(model, kv, x, {i: (0, 8, 0.0) for i in range(3)})
    assert torch.allclose(plain, zero_b, atol=1e-5)
    masked = _logits_with_cache(model, kv, x, {i: (0, 8) for i in range(3)})
    near = _logits_with_cache(model, kv, x, {i: (0, 8, -60.0) for i in range(3)})
    assert torch.allclose(masked, near, atol=1e-4)
    up = _logits_with_cache(model, kv, x, {i: (0, 8, 2.0) for i in range(3)})
    assert not torch.allclose(plain, up, atol=1e-3)
    # bias never makes a causally hidden slot visible
    m = build_span_mask(None, q_len=2, past_len=1, span=(0, 3), batch=1,
                        dtype=torch.float32, device=torch.device("cpu"), bias=3.0)
    assert m[0, 0, 0, 2] == torch.finfo(torch.float32).min and m[0, 0, 0, 0] == 3.0


def test_spec_list_applies_in_order():
    from lakv.span_mask import _normalise_spec
    assert _normalise_spec((0, 4)) == [(0, 4, float("-inf"))]
    assert _normalise_spec([(0, 4, -1.0), (6, 8)]) == [(0, 4, -1.0), (6, 8, float("-inf"))]
    with pytest.raises(ValueError):
        _normalise_spec([(1,)])

