"""Decision D11 (docs/PROTOCOL_V2.md): the random arm's noise is seeded (--fix_d11).

Without the switch the noise comes from the global RNG and differs on every run. With it, the noise depends only on
(audit seed, question, hop). Tiny random-weight model on CPU, fp32 and bf16.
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
    build_probe_pipeline,
    force_stop_at_step,
    make_tiny_model,
)
from lakv.causal_audit import apply_causal_audit, seeded_generator  # noqa: E402
from lakv.protocol import ProtocolSwitches  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
D11 = ProtocolSwitches(fix_d11=True)


def real_cache(dtype=torch.float32):
    return tuple((torch.randn(1, 2, 8, 4).to(dtype), torch.randn(1, 2, 8, 4).to(dtype)) for _ in range(2))


def same(first, second):
    return all(torch.equal(a, b) for (ka, va), (kb, vb) in zip(first, second) for a, b in ((ka, kb), (va, vb)))


# ── the generator ───────────────────────────────────────────────────────────

def test_the_seeded_generator_gives_the_same_numbers_for_the_same_arguments():
    first = torch.randn(5, generator=seeded_generator("cpu", 0, "q", 1))
    second = torch.randn(5, generator=seeded_generator("cpu", 0, "q", 1))
    assert torch.equal(first, second)


@pytest.mark.parametrize("other", [(1, "q", 1), (0, "other question", 1), (0, "q", 2)])
def test_the_seeded_generator_changes_with_seed_question_and_hop(other):
    first = torch.randn(5, generator=seeded_generator("cpu", 0, "q", 1))
    second = torch.randn(5, generator=seeded_generator("cpu", *other))
    assert not torch.equal(first, second)


# ── apply_causal_audit ──────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
def test_with_seed_random_the_same_question_and_hop_get_the_same_noise(dtype_name):
    kv = real_cache(DTYPES[dtype_name])
    first, _ = apply_causal_audit("random", kv, agent_idx=1, question_key="q", seed_random=True)
    second, _ = apply_causal_audit("random", kv, agent_idx=1, question_key="q", seed_random=True)
    assert same(first, second)
    assert first[0][0].dtype == DTYPES[dtype_name]


def test_without_seed_random_the_noise_differs_on_every_call():
    kv = real_cache()
    first, _ = apply_causal_audit("random", kv, agent_idx=1, question_key="q")
    second, _ = apply_causal_audit("random", kv, agent_idx=1, question_key="q")
    assert not same(first, second)


def test_seeded_noise_differs_between_questions_hops_and_audit_seeds():
    kv = real_cache()
    base, _ = apply_causal_audit("random", kv, agent_idx=1, question_key="q", seed_random=True)
    other_question, _ = apply_causal_audit("random", kv, agent_idx=1, question_key="p", seed_random=True)
    other_hop, _ = apply_causal_audit("random", kv, agent_idx=2, question_key="q", seed_random=True)
    other_seed, _ = apply_causal_audit("random", kv, agent_idx=1, question_key="q", audit_seed=7, seed_random=True)
    for other in (other_question, other_hop, other_seed):
        assert not same(base, other)


def test_an_explicit_generator_wins_over_seed_random():
    kv = real_cache()
    generator_a = torch.Generator().manual_seed(123)
    generator_b = torch.Generator().manual_seed(123)
    first, _ = apply_causal_audit("random", kv, 1, "q", generator=generator_a, seed_random=True)
    second, _ = apply_causal_audit("random", kv, 1, "other", generator=generator_b, seed_random=True)
    assert same(first, second)


def test_seeded_noise_still_matches_each_tensors_mean_and_std():
    kv = tuple((torch.randn(1, 2, 400, 8) * 3 + 2, torch.randn(1, 2, 400, 8) * 0.5 - 1) for _ in range(2))
    noise, _ = apply_causal_audit("random", kv, agent_idx=1, question_key="q", seed_random=True)
    for (real_k, real_v), (noise_k, noise_v) in zip(kv, noise):
        assert abs(float(noise_k.mean() - real_k.mean())) < 0.2 and abs(float(noise_k.std() / real_k.std()) - 1) < 0.1
        assert abs(float(noise_v.mean() - real_v.mean())) < 0.1 and abs(float(noise_v.std() / real_v.std()) - 1) < 0.1


def test_the_other_modes_ignore_seed_random():
    kv = real_cache()
    zeroed, _ = apply_causal_audit("zeroed", kv, 1, "q", seed_random=True)
    assert all(float(k.abs().sum()) == 0 and float(v.abs().sum()) == 0 for k, v in zeroed)


# ── the pipeline ────────────────────────────────────────────────────────────

def run_random_arm(switches, dtype, question=0, global_seed=0):
    """One run of the random arm. The global RNG is reset to `global_seed` after the model is built (building the
    tiny model seeds it, which would otherwise make every run start from the same global state)."""
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    force_stop_at_step(model, STOP_IDS["qwen"][0], 6)
    torch.manual_seed(global_seed)
    pipe = build_probe_pipeline(model.to(dtype), TemplateTokenizer("qwen"), ARM_CONFIGS["random"], switches=switches)
    recorder = HopCaches(pipe)
    recorder.install()
    try:
        pipe.run(fake_question(question))
    finally:
        recorder.uninstall()
    return recorder


@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
def test_with_the_switch_two_runs_of_the_random_arm_are_identical_whatever_the_global_rng(dtype_name):
    first = run_random_arm(D11, DTYPES[dtype_name], global_seed=1)
    second = run_random_arm(D11, DTYPES[dtype_name], global_seed=2)
    assert same(first.injected[1], second.injected[1])
    assert [hop["gen_ids"] for hop in first.hops] == [hop["gen_ids"] for hop in second.hops]


def test_without_the_switch_two_runs_of_the_random_arm_get_different_noise():
    first = run_random_arm(ProtocolSwitches(), torch.float32, global_seed=1)
    second = run_random_arm(ProtocolSwitches(), torch.float32, global_seed=2)
    assert not same(first.injected[1], second.injected[1])


def test_with_the_switch_two_questions_get_different_noise():
    first = run_random_arm(D11, torch.float32, question=0)
    second = run_random_arm(D11, torch.float32, question=1)
    assert first.injected[1][0][0].shape != second.injected[1][0][0].shape or not same(first.injected[1],
                                                                                        second.injected[1])


def test_the_evaluator_copies_the_switch_onto_the_pipeline_config():
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    for switches in (ProtocolSwitches(), D11):
        pipe = build_probe_pipeline(model, TemplateTokenizer("qwen"), ARM_CONFIGS["random"], switches=switches)
        assert pipe.config.fix_d11 == switches.fix_d11
