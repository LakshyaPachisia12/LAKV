"""CPU tests for harness/memory.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.memory import a1_peak_estimate, kv_bytes_per_token, qwen2_param_count  # noqa: E402


def test_qwen25_3b_param_count_matches_published_size():
    # Qwen2.5-3B is published as 3.09B parameters (tied embeddings).
    n = qwen2_param_count(hidden=2048, layers=36, heads=16, kv_heads=2, intermediate=11008,
                          vocab=151936, tied_embeddings=True)
    assert n == pytest.approx(3.09e9, rel=0.01)


def test_qwen25_7b_param_count_matches_published_size():
    # Qwen2.5-7B is published as 7.61B parameters (untied embeddings).
    n = qwen2_param_count(hidden=3584, layers=28, heads=28, kv_heads=4, intermediate=18944,
                          vocab=152064, tied_embeddings=False)
    assert n == pytest.approx(7.61e9, rel=0.01)


def test_kv_bytes_per_token():
    assert kv_bytes_per_token(layers=36, kv_heads=2, head_dim=128, bytes_per_value=4) == 73728


def test_peak_estimate_adds_up():
    est = a1_peak_estimate(n_params=1_000_000_000, layers=2, heads=2, kv_heads=1, head_dim=4,
                           intermediate=10, vocab=100, bytes_per_value=4, max_seq=10,
                           max_receiver_tokens=5, overhead_gb=1.0)
    assert est["weights"] == pytest.approx(4.0)
    parts = (est["weights"] + est["caches"] + est["logits"] + est["attention_one_layer"]
             + est["mlp_activations"] + est["overhead"])
    assert est["total"] == pytest.approx(parts)


def test_a1_worst_case_lengths():
    from harness.memory import a1_worst_case_lengths
    out = a1_worst_case_lengths(hop0_prompt=3141, receiver_prompt=114, budget=512, n_agents=3)
    assert out == {"max_seq": 3141 + 512 + 2 * (114 + 512), "max_receiver_tokens": 626}
