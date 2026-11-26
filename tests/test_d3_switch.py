"""Decision D3 (docs/PROTOCOL_V2.md): the relayed sender turn ends with its stop token, and a later prompt has no second BOS.

All on the tiny random-weight model (CPU), fp32 and bf16, with the fake template tokenizers. What is checked:
- the cache the receiver gets equals the model run over the v2 token stream (prompt + generated + stop token);
- natural stop, capped hop and empty generation each append the right tokens;
- a Mistral later prompt has no BOS when a cache precedes it, the none arm (no cache) keeps it;
- with the switch off the pipeline still relays the old stream.
"""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, TemplateTokenizer, fake_question  # noqa: E402
from harness.arm_parity import (  # noqa: E402
    ARM_CONFIGS,
    HopIds,
    build_probe_pipeline,
    force_stop_at_step,
    make_tiny_model,
)
from lakv.protocol import relayed_turn_ids  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def tiny_model(style, dtype, stop_step=None):
    """Tiny model. stop_step=None: never stops by itself (hops hit the token cap)."""
    model = make_tiny_model(VOCAB, STOP_IDS[style])
    if stop_step is not None:
        force_stop_at_step(model, STOP_IDS[style][0], stop_step)
    return model.to(dtype)


class CaptureInjected(HopIds):
    """HopIds that also keeps the cache each receiver hop was handed."""

    def __init__(self, pipe):
        super().__init__(pipe)
        self.injected = {}

    def _intermediate(self, input_ids, injected_kv_tuple=None, **kwargs):
        self.injected[len(self.hops)] = injected_kv_tuple
        return super()._intermediate(input_ids, injected_kv_tuple, **kwargs)

    def _final(self, input_ids, injected_kv_tuple=None, **kwargs):
        self.injected[len(self.hops)] = injected_kv_tuple
        return super()._final(input_ids, injected_kv_tuple, **kwargs)


def run_chain(model, tokenizer, arm, fix_d3, budget=None, question=0):
    pipe = build_probe_pipeline(model, tokenizer, ARM_CONFIGS[arm], fix_d3=fix_d3)
    if budget is not None:
        pipe.config.intermediate_max_new_tokens = budget
        pipe.config.final_max_new_tokens = budget
    recorder = CaptureInjected(pipe)
    recorder.install()
    try:
        pipe.run(fake_question(question))
    finally:
        recorder.uninstall()
    return pipe, recorder


def teacher_forced_cache(pipe, ids):
    """The cache of one plain forward pass over `ids`, as the pipeline's own (key, value) tuples."""
    tokens = torch.tensor([ids])
    with torch.no_grad():
        out = pipe.model(input_ids=tokens, use_cache=True)
    return pipe._to_tuple(out.past_key_values)


def cache_difference(cache_a, cache_b):
    worst = 0.0
    for (key_a, value_a), (key_b, value_b) in zip(cache_a, cache_b):
        worst = max(worst, float((key_a.float() - key_b.float()).abs().max()),
                    float((value_a.float() - value_b.float()).abs().max()))
    return worst


@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
@pytest.mark.parametrize("style", ["qwen", "mistral"])
def test_relayed_cache_equals_the_model_run_over_the_v2_token_stream(style, dtype_name):
    model = tiny_model(style, DTYPES[dtype_name], stop_step=6)
    tokenizer = TemplateTokenizer(style)
    pipe, recorder = run_chain(model, tokenizer, "real", fix_d3=True)
    first = recorder.hops[0]
    stream = relayed_turn_ids(first["prompt_ids"], first["gen_ids"], pipe._eos_ids, tokenizer.eos_token_id)
    handed_over = recorder.injected[1]
    assert int(handed_over[0][0].shape[2]) == len(stream)
    tolerance = 1e-4 if dtype_name == "fp32" else 0.1
    assert cache_difference(handed_over, teacher_forced_cache(pipe, stream)) < tolerance


@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
def test_natural_stop_appends_exactly_the_stop_token(dtype_name):
    model = tiny_model("qwen", DTYPES[dtype_name], stop_step=6)
    pipe, _recorder = run_chain(model, TemplateTokenizer("qwen"), "real", fix_d3=True)
    for entry in pipe.last_run_d3_log:
        assert entry["capped"] is False
        assert entry["appended_token_ids"] == [STOP_IDS["qwen"][0]]


@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
def test_a_capped_hop_gets_its_last_token_and_a_stop_token(dtype_name):
    model = tiny_model("qwen", DTYPES[dtype_name], stop_step=None)
    pipe, recorder = run_chain(model, TemplateTokenizer("qwen"), "real", fix_d3=True, budget=3)
    assert len(pipe.last_run_d3_log) == 2
    for entry in pipe.last_run_d3_log:
        assert entry["capped"] is True
        assert len(entry["appended_token_ids"]) == 2
        assert entry["appended_token_ids"][1] == STOP_IDS["qwen"][0]
        assert entry["appended_token_ids"][0] == recorder.hops[entry["agent_idx"]]["gen_ids"][-1]


def test_a_capped_hop_cache_equals_the_model_run_over_the_v2_stream():
    model = tiny_model("qwen", torch.float32, stop_step=None)
    tokenizer = TemplateTokenizer("qwen")
    pipe, recorder = run_chain(model, tokenizer, "real", fix_d3=True, budget=3)
    first = recorder.hops[0]
    stream = relayed_turn_ids(first["prompt_ids"], first["gen_ids"], pipe._eos_ids, tokenizer.eos_token_id)
    assert cache_difference(recorder.injected[1], teacher_forced_cache(pipe, stream)) < 1e-4


def test_an_empty_generation_relays_just_the_stop_token():
    """Hop 0 generates through model.generate (its ids end with the stop token); a receiver hop whose very first
    sampled token is the stop token keeps no generated ids at all."""
    model = tiny_model("qwen", torch.float32, stop_step=0)
    stop = STOP_IDS["qwen"][0]
    pipe, recorder = run_chain(model, TemplateTokenizer("qwen"), "real", fix_d3=True)
    assert recorder.hops[0]["gen_ids"] == [stop]
    assert pipe.last_run_d3_log[0]["appended_token_ids"] == [stop]
    assert recorder.hops[1]["gen_ids"] == []
    assert pipe.last_run_d3_log[1]["appended_token_ids"] == [stop]
    assert pipe.last_run_d3_log[1]["capped"] is False


def test_each_hop_adds_the_tail_to_the_cache_it_hands_on():
    model = tiny_model("qwen", torch.float32, stop_step=6)
    pipe, recorder = run_chain(model, TemplateTokenizer("qwen"), "real", fix_d3=True)
    first = recorder.hops[0]
    tail = pipe.last_run_d3_log[0]["appended_token_ids"]
    expected = first["injected_len"] + len(first["prompt_ids"]) + first["n_gen_in_cache"] + len(tail)
    assert recorder.hops[1]["injected_len"] == expected


def test_the_d3_log_has_one_entry_per_relaying_hop_and_resets_each_run():
    model = tiny_model("qwen", torch.float32, stop_step=6)
    pipe, _recorder = run_chain(model, TemplateTokenizer("qwen"), "real", fix_d3=True)
    assert [e["agent_idx"] for e in pipe.last_run_d3_log] == [0, 1]
    pipe.run(fake_question(1))
    assert [e["agent_idx"] for e in pipe.last_run_d3_log] == [0, 1]


# ── Mistral BOS ─────────────────────────────────────────────────────────────

def hop_prompt_starts_with_bos(recorder, tokenizer):
    bos = tokenizer.bos_token_id
    return [hop["prompt_ids"][0] == bos for hop in recorder.hops]


@pytest.mark.parametrize("arm", ["real", "zeroed", "random"])
def test_mistral_later_prompts_lose_their_bos_when_a_cache_precedes_them(arm):
    tokenizer = TemplateTokenizer("mistral")
    model = tiny_model("mistral", torch.float32, stop_step=6)
    _pipe, recorder = run_chain(model, tokenizer, arm, fix_d3=True)
    assert hop_prompt_starts_with_bos(recorder, tokenizer) == [True, False, False]


def test_mistral_none_arm_keeps_its_bos_because_no_cache_precedes_the_prompt():
    tokenizer = TemplateTokenizer("mistral")
    model = tiny_model("mistral", torch.float32, stop_step=6)
    _pipe, recorder = run_chain(model, tokenizer, "none", fix_d3=True)
    assert hop_prompt_starts_with_bos(recorder, tokenizer) == [True, True, True]


def test_qwen_prompts_are_not_changed_by_the_bos_rule():
    tokenizer = TemplateTokenizer("qwen")
    model = tiny_model("qwen", torch.float32, stop_step=6)
    _pipe_off, rec_off = run_chain(model, tokenizer, "real", fix_d3=False)
    _pipe_on, rec_on = run_chain(model, tokenizer, "real", fix_d3=True)
    assert [h["prompt_ids"] for h in rec_on.hops] == [h["prompt_ids"] for h in rec_off.hops]


def test_the_stripped_prompt_is_the_old_prompt_without_its_first_token():
    tokenizer = TemplateTokenizer("mistral")
    model = tiny_model("mistral", torch.float32, stop_step=6)
    _p, rec_off = run_chain(model, tokenizer, "real", fix_d3=False)
    _p, rec_on = run_chain(model, tokenizer, "real", fix_d3=True)
    for hop in (1, 2):
        assert rec_on.hops[hop]["prompt_ids"] == rec_off.hops[hop]["prompt_ids"][1:]


# ── switch off ──────────────────────────────────────────────────────────────

def test_without_the_switch_every_relayed_turn_still_lacks_its_stop_token():
    model = tiny_model("qwen", torch.float32, stop_step=6)
    pipe, recorder = run_chain(model, TemplateTokenizer("qwen"), "real", fix_d3=False)
    assert pipe.last_run_d3_log == []
    first = recorder.hops[0]
    old_length = first["injected_len"] + len(first["prompt_ids"]) + first["n_gen_in_cache"]
    assert recorder.hops[1]["injected_len"] == old_length


def test_the_switch_is_refused_with_offset_correction():
    from lakv.evaluator import Evaluator
    from lakv.protocol import ProtocolSwitches

    model = tiny_model("qwen", torch.float32, stop_step=6)
    evaluator = Evaluator(model, TemplateTokenizer("qwen"), device="cpu", switches=ProtocolSwitches(fix_d3=True))
    with pytest.raises(ValueError):
        evaluator._build_pipeline("E", None, dataset="hotpotqa", greedy=True)
