"""Decision D1 (docs/PROTOCOL_V2.md): the repetition penalty covers the current turn's generated tokens only.

Two switches: --fix_d1_hop0 (hop 0) and --fix_d1_receivers (hops 1 and 2). A hop with no cache to continue (hop 0
always; any receiver of the none arm) used to generate through model.generate() on the whole prompt, so its penalty
also covered the prompt and its first token was penalised. With the switch on it is primed with one forward pass and
decodes like a hop that has a cache.

All on the tiny random-weight model (CPU), fp32 and bf16, with the fake template tokenizers. What is checked:
- which tokens the penalty sees (the size of the sequence generate() is handed, the pipeline's own first-token picks);
- the two switches act on their own hops only, and a cache arm is not changed by them;
- the tokens a primed hop generates equal a plain reference decode (penalty over generated tokens only);
- the cache a primed hop hands on equals a forward pass over its prompt and generated tokens, in fp32 and bf16;
- the helpers `_prime_without_cache` and `_cache_and_length`.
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
    HopCaches,
    PenaltyScopeRecorder,
    build_probe_pipeline,
    cache_difference,
    force_stop_at_step,
    make_tiny_model,
    teacher_forced_cache,
)
from lakv.protocol import ProtocolSwitches, relayed_turn_ids  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
HOP0 = ProtocolSwitches(fix_d1_hop0=True)
RECEIVERS = ProtocolSwitches(fix_d1_receivers=True)
BOTH = ProtocolSwitches(fix_d1_hop0=True, fix_d1_receivers=True)
OFF = ProtocolSwitches()


def tiny_model(style="qwen", dtype=torch.float32, stop_step=6):
    model = make_tiny_model(VOCAB, STOP_IDS[style])
    if stop_step is not None:
        force_stop_at_step(model, STOP_IDS[style][0], stop_step)
    return model.to(dtype)


def run_arm(model, arm, switches, style="qwen", penalty=None, budget=None, question=0):
    """Run one question through one arm. Returns (pipe, hop recorder, generate() calls)."""
    pipe = build_probe_pipeline(model, TemplateTokenizer(style), ARM_CONFIGS[arm], switches=switches)
    if penalty is not None:
        pipe.config.generation_kwargs = dict(pipe.config.generation_kwargs, repetition_penalty=penalty)
    if budget is not None:
        pipe.config.intermediate_max_new_tokens = budget
        pipe.config.final_max_new_tokens = budget
    scope = PenaltyScopeRecorder(model, pipe)
    scope.install()
    recorder = HopCaches(pipe)
    recorder.install()
    try:
        pipe.run(fake_question(question))
    finally:
        scope.uninstall()
        recorder.uninstall()
    return pipe, recorder, scope


def reference_generation(model, prompt_ids, penalty, max_new, stop_ids):
    """Greedy decode with the penalty over this turn's generated tokens only (the first token is unpenalised)."""
    with torch.no_grad():
        out = model(input_ids=torch.tensor([list(prompt_ids)]), use_cache=True)
        logits = out.logits[0, -1].clone()
        cache = out.past_key_values
        generated = []
        for _ in range(max_new):
            scores = logits.clone()
            for token in set(generated):
                scores[token] = scores[token] * penalty if scores[token] < 0 else scores[token] / penalty
            token = int(scores.argmax())
            if token in stop_ids and not generated:
                return []
            generated.append(token)
            if token in stop_ids:
                break
            out = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True)
            logits = out.logits[0, -1].clone()
            cache = out.past_key_values
    return generated


# ── what the penalty sees ───────────────────────────────────────────────────

def test_legacy_none_arm_receivers_hand_the_whole_prompt_to_generate():
    _pipe, recorder, scope = run_arm(tiny_model(), "none", OFF)
    for hop in (1, 2):
        assert scope.generate_calls[hop]["input_len"] == len(recorder.hops[hop]["prompt_ids"])


def test_with_the_receivers_switch_a_none_arm_receiver_hands_generate_one_token():
    _pipe, _recorder, scope = run_arm(tiny_model(), "none", RECEIVERS)
    for hop in (1, 2):
        assert scope.generate_calls[hop]["input_len"] == 1


def test_the_receivers_switch_leaves_hop_0_on_the_legacy_path():
    _pipe, recorder, scope = run_arm(tiny_model(), "none", RECEIVERS)
    assert scope.generate_calls[0]["input_len"] == len(recorder.hops[0]["prompt_ids"])


def test_the_hop0_switch_changes_hop_0_only():
    _pipe, recorder, scope = run_arm(tiny_model(), "none", HOP0)
    assert scope.generate_calls[0]["input_len"] == 1
    for hop in (1, 2):
        assert scope.generate_calls[hop]["input_len"] == len(recorder.hops[hop]["prompt_ids"])


def test_first_token_picks_by_the_pipeline_with_nothing_to_penalise():
    """Legacy none arm: 0 (generate() picks the first token itself). Receivers on: one per receiver hop. Both on: 3."""
    counts = {}
    for name, switches in (("off", OFF), ("receivers", RECEIVERS), ("both", BOTH)):
        _pipe, _recorder, scope = run_arm(tiny_model(), "none", switches)
        counts[name] = sum(1 for call in scope.first_token_calls if call["n_generated_ids_given"] == 0)
    assert counts == {"off": 0, "receivers": 2, "both": 3}


def test_every_arm_makes_the_same_first_token_picks_with_both_switches():
    counts = {}
    for arm in ("real", "none", "zeroed", "random"):
        _pipe, _recorder, scope = run_arm(tiny_model(), arm, BOTH)
        counts[arm] = sum(1 for call in scope.first_token_calls if call["n_generated_ids_given"] == 0)
    assert set(counts.values()) == {3}


def test_a_cache_arm_is_not_changed_by_the_receivers_switch():
    model = tiny_model()
    _p, off, _s = run_arm(model, "real", OFF, penalty=3.0, budget=6)
    _p, on, _s = run_arm(model, "real", RECEIVERS, penalty=3.0, budget=6)
    assert [h["gen_ids"] for h in on.hops] == [h["gen_ids"] for h in off.hops]
    assert [h["prompt_ids"] for h in on.hops] == [h["prompt_ids"] for h in off.hops]


# ── the tokens a primed hop generates ───────────────────────────────────────

@pytest.mark.parametrize("style", ["qwen", "mistral"])
def test_a_primed_none_arm_hop_equals_the_reference_decode(style):
    model = tiny_model(style, stop_step=None)
    stops = set(STOP_IDS[style])
    _pipe, recorder, _scope = run_arm(model, "none", BOTH, style=style, penalty=3.0, budget=6)
    for hop in range(3):
        record = recorder.hops[hop]
        expected = reference_generation(model, record["prompt_ids"], 3.0, 6, stops)
        if hop < 2:
            assert record["gen_ids"] == expected
    assert len(recorder.hops[1]["gen_ids"]) > 1


def test_the_legacy_none_arm_hop_generates_differently_when_the_penalty_is_strong():
    """With a strong penalty the legacy scope (prompt tokens penalised) and the D1 scope give different tokens; this
    is what the switch is for. If it ever prints the same, raise the penalty or change the seed."""
    model = tiny_model(stop_step=None)
    _p, legacy, _s = run_arm(model, "none", OFF, penalty=50.0, budget=6)
    _p, fixed, _s = run_arm(model, "none", BOTH, penalty=50.0, budget=6)
    assert legacy.hops[1]["gen_ids"] != fixed.hops[1]["gen_ids"]


# ── the cache a primed hop hands on ─────────────────────────────────────────

@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
def test_a_primed_hop_0_hands_on_the_cache_of_its_prompt_and_generated_tokens(dtype_name):
    model = tiny_model(dtype=DTYPES[dtype_name], stop_step=6)
    pipe, recorder, _scope = run_arm(model, "real", HOP0)
    record = recorder.hops[0]
    stream = record["prompt_ids"] + record["gen_ids"][:-1]
    tolerance = 1e-4 if dtype_name == "fp32" else 0.1
    assert int(recorder.returned[0][0][0].shape[2]) == len(stream)
    assert cache_difference(recorder.returned[0], teacher_forced_cache(pipe, stream)) < tolerance


@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
def test_the_whole_v2_stream_with_d3_and_d1_equals_a_forward_pass(dtype_name):
    """D3 and both D1 switches together: what the receiver is handed is the model run over the relayed turn."""
    model = tiny_model(dtype=DTYPES[dtype_name], stop_step=6)
    switches = ProtocolSwitches(fix_d3=True, fix_d1_hop0=True, fix_d1_receivers=True)
    pipe, recorder, _scope = run_arm(model, "real", switches)
    first = recorder.hops[0]
    stream = relayed_turn_ids(first["prompt_ids"], first["gen_ids"], pipe._eos_ids, pipe.tokenizer.eos_token_id)
    tolerance = 1e-4 if dtype_name == "fp32" else 0.1
    assert cache_difference(recorder.injected[1], teacher_forced_cache(pipe, stream)) < tolerance


def test_a_primed_hop_0_returns_the_same_hidden_states_as_the_legacy_hop():
    model = tiny_model()
    legacy = build_probe_pipeline(model, TemplateTokenizer("qwen"), ARM_CONFIGS["real"], switches=OFF)
    fixed = build_probe_pipeline(model, TemplateTokenizer("qwen"), ARM_CONFIGS["real"], switches=HOP0)
    input_ids = legacy._agent_input_ids(fake_question(0), 0)
    _kv, hidden_legacy, _text = legacy._generate_intermediate_with_hidden(input_ids)
    _kv, hidden_fixed, _text = fixed._generate_intermediate_with_hidden(input_ids)
    assert hidden_fixed.shape == hidden_legacy.shape
    assert float((hidden_fixed - hidden_legacy).abs().max()) < 1e-4


def test_a_primed_hop_that_stops_at_once_hands_on_just_its_prompt():
    model = tiny_model(stop_step=0)
    pipe, recorder, _scope = run_arm(model, "none", BOTH)
    for hop in range(2):
        assert recorder.hops[hop]["gen_ids"] == []
        assert int(recorder.returned[hop][0][0].shape[2]) == len(recorder.hops[hop]["prompt_ids"])


# ── helpers ─────────────────────────────────────────────────────────────────

def test_prime_without_cache_follows_the_switch_of_the_current_hop():
    model = tiny_model()
    for switches, expected in ((OFF, (False, False, False)), (HOP0, (True, False, False)),
                               (RECEIVERS, (False, True, True)), (BOTH, (True, True, True))):
        pipe = build_probe_pipeline(model, TemplateTokenizer("qwen"), ARM_CONFIGS["real"], switches=switches)
        seen = []
        for hop in range(3):
            pipe._current_agent_idx = hop
            seen.append(pipe._prime_without_cache())
        assert tuple(seen) == expected


def test_the_pipeline_records_which_hop_it_is_generating():
    model = tiny_model()
    pipe, _recorder, _scope = run_arm(model, "real", OFF)
    assert pipe._current_agent_idx == 2


def test_cache_and_length_gives_an_empty_cache_for_none_and_the_real_length_otherwise():
    model = tiny_model()
    pipe = build_probe_pipeline(model, TemplateTokenizer("qwen"), ARM_CONFIGS["real"], switches=OFF)
    cache, length = pipe._cache_and_length(None)
    assert length == 0 and cache.get_seq_length() == 0
    tuple_cache = teacher_forced_cache(pipe, [1, 2, 3, 4, 5])
    cache, length = pipe._cache_and_length(tuple_cache)
    assert length == 5 and cache.get_seq_length() == 5


def test_the_evaluator_copies_both_switches_onto_the_pipeline_config():
    model = tiny_model()
    for switches in (OFF, HOP0, RECEIVERS, BOTH):
        pipe = build_probe_pipeline(model, TemplateTokenizer("qwen"), ARM_CONFIGS["real"], switches=switches)
        assert pipe.config.fix_d1_hop0 == switches.fix_d1_hop0
        assert pipe.config.fix_d1_receivers == switches.fix_d1_receivers
