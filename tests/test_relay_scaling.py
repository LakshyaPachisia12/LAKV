"""relay_scaling.prefill: chunked prefill with last-position logits equals one full pass (tiny random model, CPU)."""
import importlib.util
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

spec = importlib.util.spec_from_file_location("relay_scaling", Path(__file__).resolve().parent.parent / "scripts" / "relay_scaling.py")
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=512)
    return Qwen2ForCausalLM(cfg).eval()


def full_token(model, ids):
    with torch.no_grad():
        return int(model(input_ids=ids, use_cache=False).logits[0, -1].argmax())


def test_chunked_prefill_matches_full_pass(model):
    ids = torch.randint(0, 300, (1, 150))
    with torch.no_grad():
        for chunk in (1, 16, 64, 150, 1024):
            assert rs.first_token(model, ids, chunk=chunk) == full_token(model, ids)


def test_continuing_from_a_cache_matches_text_path(model):
    relay = torch.randint(0, 300, (1, 100))
    recv = torch.randint(0, 300, (1, 12))
    with torch.no_grad():
        cache, _ = rs.prefill(model, relay, chunk=32)
        kv = rs.LAKVPipeline._to_tuple(cache)
        via_cache = rs.first_token(model, recv, rs.copy_cache(kv), 100, chunk=8)
        via_text = rs.first_token(model, torch.cat([relay, recv], dim=1), chunk=32)
    assert via_cache == via_text == full_token(model, torch.cat([relay, recv], dim=1))


def test_cache_length_and_bytes(model):
    ids = torch.randint(0, 300, (1, 70))
    with torch.no_grad():
        cache, _ = rs.prefill(model, ids, chunk=16)
    kv = rs.LAKVPipeline._to_tuple(cache)
    assert kv[0][0].shape[2] == 70
    assert rs.cache_bytes(kv) == 2 * 2 * 1 * 2 * 70 * 8 * 4   # layers * (k,v) * batch * kv heads * len * head_dim * fp32
