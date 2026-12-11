"""llama3 RoPE (Llama-3.1): the D3 relay is right on the generate() path; the fan-in merge shifts cached keys with the
model's own frequencies, and the other places that shift keys refuse it.

A tiny random Llama on CPU. Its RoPE settings are the ones published for Llama-3.1, except for a smaller
original_max_position_embeddings. The real config was not checked: the repo is gated."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, RoundTripTokenizer, fake_question  # noqa: E402
from harness.arm_parity import (HopCaches, cache_difference, force_stop_at_step,  # noqa: E402
                                teacher_forced_cache)
from harness.condition_runner import FixedBudgetEvaluator  # noqa: E402
from lakv.anchor_table import AnchorTable, require_unscaled_rope  # noqa: E402
from lakv.pipeline import LAKVPipeline  # noqa: E402
from lakv.protocol import relayed_turn_ids, resolve_switches  # noqa: E402
from lakv.recursive_pipeline import RecursiveKVPipeline  # noqa: E402
from lakv.rlm_repl_kv import RLMKVSession  # noqa: E402

LLAMA3_ROPE = {"rope_type": "llama3", "rope_theta": 500000.0, "factor": 8.0, "low_freq_factor": 1.0,
               "high_freq_factor": 4.0, "original_max_position_embeddings": 4096}
TOLERANCE = 1e-5
BUDGETS = [12, 5]   # stops by itself at step 6, or hits its limit
BUDGET_IDS = ["natural_stop", "capped"]


def make_tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    stop_ids = STOP_IDS["qwen"]
    config = LlamaConfig(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192,
                         eos_token_id=stop_ids, bos_token_id=stop_ids[0], pad_token_id=stop_ids[0],
                         rope_parameters=dict(LLAMA3_ROPE))
    model = LlamaForCausalLM(config).eval()
    model.generation_config.eos_token_id = stop_ids
    model.generation_config.pad_token_id = stop_ids[0]
    force_stop_at_step(model, stop_ids[0], 6)
    return model


def make_evaluator(budget, pool_kind="on_demand"):
    return FixedBudgetEvaluator(make_tiny_llama(), RoundTripTokenizer("qwen"), "cpu", resolve_switches("v2", {}),
                                budget, pool_kind)


def test_the_tiny_model_really_uses_llama3_frequencies():
    model = make_tiny_llama()
    plain = 1.0 / (LLAMA3_ROPE["rope_theta"] ** (torch.arange(0, 8, 2).float() / 8))
    assert not torch.allclose(model.model.rotary_emb.inv_freq, plain)


@pytest.mark.parametrize("budget", BUDGETS, ids=BUDGET_IDS)
def test_the_relayed_cache_holds_every_token_once(budget):
    pipe, _ = make_evaluator(budget)._build_pipeline("A_nopass", None, dataset="hotpotqa", greedy=True)
    recorder = HopCaches(pipe)
    recorder.install()
    pipe.run(fake_question(3))

    stream = []
    for hop in (0, 1):
        turn = recorder.hops[hop]
        stream += relayed_turn_ids(turn["prompt_ids"], turn["gen_ids"], pipe._eos_ids, pipe.tokenizer.eos_token_id)
        relayed = recorder.injected[hop + 1]
        assert relayed[0][0].shape[2] == len(stream)
        assert cache_difference(relayed, teacher_forced_cache(pipe, stream)) < TOLERANCE
        assert pipe.last_run_d3_log[hop]["capped"] is (budget == 5)


def test_the_old_manual_path_relays_the_last_token_twice(monkeypatch):
    """The bug that this routing fixes. If this ever fails, the manual loop has been made to work with D3."""
    monkeypatch.setattr(LAKVPipeline, "_uses_nondefault_rope_scaling", lambda self: True)
    pipe, _ = make_evaluator(12)._build_pipeline("A_nopass", None, dataset="hotpotqa", greedy=True)
    pipe.run(fake_question(3))
    gen_ids = pipe._run_trace[0]["gen_ids"]
    assert pipe._run_trace[0]["cache_gen_len"] == len(gen_ids) + 2   # every token, then the last one again and a stop


@pytest.mark.parametrize("budget", BUDGETS, ids=BUDGET_IDS)
def test_on_demand_donors_equal_stored_donors_exactly(tmp_path, budget):
    pools = {}
    for kind in ("stored", "on_demand"):
        evaluator = make_evaluator(budget, kind)
        pools[kind] = evaluator._new_donor_pool(tmp_path / kind, hop2_only=False)
        pipe, _ = evaluator._build_pipeline("A_nopass", None, dataset="hotpotqa", greedy=True,
                                            record_audit_pool=pools[kind])
        for index in range(5):
            pipe.run(fake_question(index))
    for hop in (1, 2):
        assert pools["stored"].size(hop) == 5
        for entry in pools["stored"].entries(hop):
            stored = pools["stored"].load_entry_kv(hop, entry["order"], "cpu")
            rebuilt = pools["on_demand"].load_entry_kv(hop, entry["order"], "cpu")
            assert cache_difference(stored, rebuilt) == 0.0


@pytest.mark.parametrize("rope, uses_manual_loop", [
    ({"rope_type": "default"}, False), (LLAMA3_ROPE, False),
    ({"rope_type": "longrope"}, True), ({"rope_type": "dynamic"}, True)])
def test_only_position_dependent_rope_uses_the_manual_loop(rope, uses_manual_loop):
    for config in (SimpleNamespace(rope_parameters=rope), SimpleNamespace(rope_scaling=rope)):
        fake_pipe = SimpleNamespace(model=SimpleNamespace(config=config))
        assert LAKVPipeline._uses_nondefault_rope_scaling(fake_pipe) is uses_manual_loop


def test_require_unscaled_rope():
    for config in (SimpleNamespace(), SimpleNamespace(rope_scaling=None),
                   SimpleNamespace(rope_parameters={"rope_type": "default", "rope_theta": 1e6})):
        require_unscaled_rope(config)
    for config in (SimpleNamespace(rope_parameters=LLAMA3_ROPE), SimpleNamespace(rope_scaling={"type": "linear"})):
        with pytest.raises(NotImplementedError, match="scaled RoPE"):
            require_unscaled_rope(config)


def _keys_at(model, ids, start):
    positions = torch.arange(start, start + ids.shape[1]).unsqueeze(0)
    with torch.no_grad():
        out = model(input_ids=ids, position_ids=positions, use_cache=True)
    return [layer.keys for layer in out.past_key_values.layers]


@pytest.mark.parametrize("shift", [1, 7, 300, -5])
def test_fanin_key_shift_equals_computing_the_keys_at_the_shifted_positions(shift):
    """What the fan-in merge relies on, with llama3 frequencies: shifting cached keys = running at the new positions."""
    model = make_tiny_llama()
    ids = torch.randint(3, VOCAB - 3, (1, 11), generator=torch.Generator().manual_seed(1))
    freqs = RecursiveKVPipeline._get_rope_theta(SimpleNamespace(model=model))
    for cached, direct in zip(_keys_at(model, ids, 10), _keys_at(model, ids, 10 + shift)):
        assert torch.allclose(AnchorTable._rope_shift_k(cached, shift=shift, theta=freqs), direct, atol=TOLERANCE)


def test_shifting_llama3_keys_from_theta_alone_would_be_wrong():
    model = make_tiny_llama()
    ids = torch.randint(3, VOCAB - 3, (1, 11), generator=torch.Generator().manual_seed(1))
    cached, direct = _keys_at(model, ids, 10)[0], _keys_at(model, ids, 310)[0]
    wrong = AnchorTable._rope_shift_k(cached, shift=300, theta=LLAMA3_ROPE["rope_theta"])
    assert not torch.allclose(wrong, direct, atol=1e-3)


@pytest.mark.parametrize("layout", [RLMKVSession, LAKVPipeline], ids=["delegation", "chain_offset_correction"])
def test_the_other_places_that_shift_cached_keys_still_refuse_llama3(layout):
    fake = SimpleNamespace(model=make_tiny_llama())
    with pytest.raises(NotImplementedError, match="scaled RoPE"):
        layout._get_rope_theta(fake)
