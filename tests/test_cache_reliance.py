"""CPU tests for lakv/cache_reliance.py and LAKVPipeline._measure_cache_reliance.

The pipeline test uses a tiny randomly initialised Qwen2 model (no download of
weights) with the real Qwen2.5 tokenizer, so it exercises the actual cache
injection / position handling / attention-backend switch code paths.
"""

import math

import pytest
import torch

from lakv.cache_reliance import (attention_mass_on_prefix, exact_mcnemar_p,
                                 mean_token_logprob, reliance_category,
                                 summarize_reliance)


# ── pure helpers ──────────────────────────────────────────────────────────────

def test_mean_token_logprob_uniform_and_peaked():
    V = 10
    uniform = torch.zeros(3, V)
    assert mean_token_logprob(uniform, torch.tensor([1, 2, 3])) == pytest.approx(-math.log(V))
    peaked = torch.full((2, V), -100.0)
    peaked[0, 4] = 100.0
    peaked[1, 7] = 100.0
    assert mean_token_logprob(peaked, torch.tensor([4, 7])) == pytest.approx(0.0, abs=1e-4)


def test_mean_token_logprob_shape_checks():
    with pytest.raises(ValueError):
        mean_token_logprob(torch.zeros(3, 5), torch.tensor([1, 2]))


def test_attention_mass_on_prefix():
    # 1 layer, 2 heads, 1 query, 4 keys; prefix = first 2 keys
    a = torch.tensor([[[[0.5, 0.25, 0.25, 0.0]], [[0.0, 0.0, 0.5, 0.5]]]])
    mean, per_layer = attention_mass_on_prefix([a, a], prefix_len=2)
    assert per_layer == pytest.approx([0.375, 0.375])
    assert mean == pytest.approx(0.375)
    with pytest.raises(ValueError):
        attention_mass_on_prefix([a], prefix_len=5)


def test_reliance_category():
    assert reliance_category(True, False) == "cache_helped"
    assert reliance_category(False, True) == "cache_hurt"
    assert reliance_category(True, True) == "both_right"
    assert reliance_category(False, False) == "both_wrong"


def test_summarize_reliance_and_mcnemar():
    recs = ([{"reliance_category": "cache_helped", "cache_logprob_gain": 1.0, "answer_changed": True}] * 8
            + [{"reliance_category": "both_right", "cache_logprob_gain": 0.0}] * 2)
    s = summarize_reliance(recs + [{"idx": 99}])  # records without reliance are ignored
    assert s["n"] == 10
    assert s["acc_with_cache"] == pytest.approx(1.0)
    assert s["acc_without_cache"] == pytest.approx(0.2)
    assert s["mean_logprob_gain"] == pytest.approx(0.8)
    assert s["mcnemar_p"] == pytest.approx(exact_mcnemar_p(8, 0))
    assert s["mcnemar_p"] < 0.01
    assert summarize_reliance([{"idx": 1}]) is None
    assert exact_mcnemar_p(0, 0) == 1.0


# ── pipeline integration (tiny random model) ─────────────────────────────────

@pytest.fixture(scope="module")
def tiny_pipeline():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    except Exception as e:  # offline machine
        pytest.skip(f"tokenizer unavailable: {e}")
    from lakv.pipeline import LAKVPipeline, PipelineConfig

    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(
        vocab_size=len(tok), hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=4096,
    )
    model = transformers.Qwen2ForCausalLM(cfg).eval()
    model.set_attn_implementation("sdpa")
    pcfg = PipelineConfig(use_layer_selection=False, compression_mode="none",
                          use_offset_correction=False, reconstruction_strategy="zeros",
                          dataset="hotpotqa", final_max_new_tokens=6,
                          intermediate_max_new_tokens=6)
    pcfg.generation_kwargs = {"do_sample": False}
    return LAKVPipeline(model, tok, pcfg, device="cpu"), model, tok


def _fake_relayed_cache(model, tok):
    ids = tok("Some relayed reasoning about the question.", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
    from lakv.pipeline import LAKVPipeline
    return LAKVPipeline._to_tuple(out.past_key_values)


def test_measure_cache_reliance_fields_and_backend_restored(tiny_pipeline):
    pipe, model, tok = tiny_pipeline
    kv = _fake_relayed_cache(model, tok)
    input_ids = tok("Question: who?", return_tensors="pt")["input_ids"]
    rel = pipe._measure_cache_reliance(input_ids, kv, "Alice Smith")
    assert rel.cache_len == kv[0][0].shape[2]
    assert rel.prompt_len == input_ids.shape[1]
    assert rel.n_answer_tokens > 0
    assert isinstance(rel.answer_no_cache, str)
    for v in (rel.logprob_with_cache, rel.logprob_without_cache):
        assert v is not None and math.isfinite(v) and v <= 1e-6  # log-probs are <= 0
    assert rel.logprob_gain == pytest.approx(rel.logprob_with_cache - rel.logprob_without_cache)
    assert rel.attn_mass_per_layer is not None and len(rel.attn_mass_per_layer) == 2
    assert 0.0 <= rel.attn_mass_on_cache <= 1.0
    assert model.config._attn_implementation == "sdpa"  # switched back after the eager pass


def test_with_cache_logprob_matches_single_pass(tiny_pipeline):
    """The two-pass (prime prompt, then score answer) log-prob must equal a
    single forward over prompt+answer on top of the same injected cache."""
    pipe, model, tok = tiny_pipeline
    kv = _fake_relayed_cache(model, tok)
    input_ids = tok("Question: who?", return_tensors="pt")["input_ids"]
    answer = "Alice Smith"
    rel = pipe._measure_cache_reliance(input_ids, kv, answer)

    ans_ids = tok(answer, return_tensors="pt", add_special_tokens=False)["input_ids"]
    full = torch.cat([input_ids, ans_ids], dim=1)
    L, P, A = kv[0][0].shape[2], input_ids.shape[1], ans_ids.shape[1]
    with torch.no_grad():
        out = model(input_ids=full, past_key_values=pipe._to_dynamic_cache(kv),
                    position_ids=torch.arange(L, L + P + A).unsqueeze(0),
                    attention_mask=torch.ones((1, L + P + A), dtype=torch.long), use_cache=True)
    expected = mean_token_logprob(out.logits[0, P - 1:P - 1 + A], ans_ids[0])
    assert rel.logprob_with_cache == pytest.approx(expected, abs=1e-4)


def test_empty_answer_skips_scoring(tiny_pipeline):
    pipe, model, tok = tiny_pipeline
    kv = _fake_relayed_cache(model, tok)
    input_ids = tok("Question: who?", return_tensors="pt")["input_ids"]
    rel = pipe._measure_cache_reliance(input_ids, kv, "")
    assert rel.n_answer_tokens == 0 and rel.logprob_gain is None and rel.attn_mass_on_cache is None


def test_run_populates_cache_reliance_only_when_enabled(tiny_pipeline):
    pipe, model, tok = tiny_pipeline
    q = "Context:\nAlice was born in Lyon.\n\nQuestion: Where was Alice born?"
    pipe.config.measure_cache_reliance = False
    assert pipe.run(q).cache_reliance is None
    pipe.config.measure_cache_reliance = True
    try:
        r = pipe.run(q)
    finally:
        pipe.config.measure_cache_reliance = False
    assert r.cache_reliance is not None
    assert r.cache_reliance.cache_len > 0
