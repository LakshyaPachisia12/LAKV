"""Decision D2 (docs/PROTOCOL_V2.md): the none_filler arms (--fix_d2).

A filler arm gives each receiver a cache of neutral filler tokens as long as the real arm's cache for that question and
hop, so the receiver prompt starts at the same position as in the real arm. Tiny random-weight model on CPU, fp32 and
bf16, fake template tokenizers. What is checked:
- the filler token streams (exact length, BOS first for Mistral, the two fillers differ);
- the helpers that read the real arm's lengths and enforce "real arm first";
- the cache a receiver is handed equals a forward pass over the filler ids, and has the real arm's length;
- the evaluator wiring: lengths recorded only with the switch on, filler arms run after the real arm, a question the
  real arm has no length for is recorded as skipped.
"""

import json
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
    FILLER_CONFIGS,
    HopCaches,
    build_probe_pipeline,
    cache_difference,
    force_stop_at_step,
    make_tiny_model,
    real_cache_lengths,
    teacher_forced_cache,
)
from lakv.evaluator import Evaluator  # noqa: E402
from lakv.filler import (  # noqa: E402
    FILLER_MODES,
    check_filler_order,
    filler_real_config,
    filler_token_ids,
    real_arm_cache_lengths,
)
from lakv.protocol import ProtocolSwitches  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
D2 = ProtocolSwitches(fix_d2=True)
D2_D3 = ProtocolSwitches(fix_d2=True, fix_d3=True)


def tiny_model(style="qwen", dtype=torch.float32):
    model = make_tiny_model(VOCAB, STOP_IDS[style])
    force_stop_at_step(model, STOP_IDS[style][0], 6)
    return model.to(dtype)


# ── filler token streams ────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", FILLER_MODES)
@pytest.mark.parametrize("length", [1, 7, 500])
def test_a_filler_has_exactly_the_requested_length(mode, length):
    assert len(filler_token_ids(TemplateTokenizer("qwen"), mode, length)) == length
    assert len(filler_token_ids(TemplateTokenizer("mistral"), mode, length)) == length


def test_a_filler_of_length_zero_is_empty():
    assert filler_token_ids(TemplateTokenizer("qwen"), "filler_a", 0) == []


def test_mistral_filler_starts_with_bos_and_qwen_has_none():
    mistral = TemplateTokenizer("mistral")
    qwen = TemplateTokenizer("qwen")
    assert filler_token_ids(mistral, "filler_a", 20)[0] == mistral.bos_token_id
    assert filler_token_ids(mistral, "filler_a", 20).count(mistral.bos_token_id) == 1
    assert qwen.bos_token_id is None


def test_the_two_fillers_are_different_streams_and_none_is_a_stop_token():
    tokenizer = TemplateTokenizer("qwen")
    stream_a = filler_token_ids(tokenizer, "filler_a", 100)
    stream_b = filler_token_ids(tokenizer, "filler_b", 100)
    assert stream_a != stream_b
    assert len(set(stream_b)) == 1
    assert not set(stream_a + stream_b) & set(STOP_IDS["qwen"])


def test_an_unknown_filler_is_refused():
    with pytest.raises(ValueError):
        filler_token_ids(TemplateTokenizer("qwen"), "filler_c", 5)


# ── helpers ─────────────────────────────────────────────────────────────────

def test_filler_real_config_strips_the_filler_suffix():
    assert filler_real_config("A_nopass_audit_filler_a") == "A_nopass"
    assert filler_real_config("A_audit_filler_b") == "A"
    assert filler_real_config("A_nopass_audit_dropped") is None
    assert filler_real_config("A_nopass") is None


def test_filler_arms_must_come_after_their_real_arm():
    check_filler_order(["A_nopass", "A_nopass_audit_filler_a", "A_nopass_audit_filler_b"], [])
    check_filler_order(["A_nopass_audit_filler_a"], ["A_nopass"])
    with pytest.raises(ValueError, match="A_nopass to run first"):
        check_filler_order(["A_nopass_audit_filler_a", "A_nopass"], [])
    with pytest.raises(ValueError):
        check_filler_order(["A_nopass_audit_dropped", "A_nopass_audit_filler_a"], [])


def test_real_arm_cache_lengths_reads_the_recorded_lengths_by_question_index():
    cell = {"per_sample": [{"idx": 4, "relay_cache_lens": [None, 10, 30]},
                           {"idx": 5, "skipped": True, "relay_cache_lens": [None, 1, 1]},
                           {"idx": 6}]}
    assert real_arm_cache_lengths(cell, 4) == [None, 10, 30]
    assert real_arm_cache_lengths(cell, 5) is None
    assert real_arm_cache_lengths(cell, 6) is None
    assert real_arm_cache_lengths(cell, 99) is None
    assert real_arm_cache_lengths(None, 4) is None


# ── the cache a receiver is handed ──────────────────────────────────────────

def run_real_then_filler(style, dtype, kind, switches):
    model = tiny_model(style, dtype)
    tokenizer = TemplateTokenizer(style)
    real_pipe = build_probe_pipeline(model, tokenizer, ARM_CONFIGS["real"], switches=switches)
    real_recorder = HopCaches(real_pipe)
    real_recorder.install()
    try:
        real_pipe.run(fake_question(0))
    finally:
        real_recorder.uninstall()
    lengths = [None] + [record["injected_len"] for record in real_recorder.hops[1:]]
    pipe = build_probe_pipeline(model, tokenizer, FILLER_CONFIGS[kind], switches=switches)
    pipe.filler_lengths = lengths
    recorder = HopCaches(pipe)
    recorder.install()
    try:
        pipe.run(fake_question(0))
    finally:
        recorder.uninstall()
    return pipe, recorder, real_recorder, lengths


@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
@pytest.mark.parametrize("kind", ["filler_a", "filler_b"])
@pytest.mark.parametrize("style", ["qwen", "mistral"])
def test_each_receiver_is_handed_a_filler_cache_of_the_real_arms_length(style, kind, dtype_name):
    pipe, recorder, _real, lengths = run_real_then_filler(style, DTYPES[dtype_name], kind, D2)
    for hop in (1, 2):
        assert int(recorder.injected[hop][0][0].shape[2]) == lengths[hop]
        ids = filler_token_ids(pipe.tokenizer, kind, lengths[hop])
        tolerance = 1e-4 if dtype_name == "fp32" else 0.1
        assert cache_difference(recorder.injected[hop], teacher_forced_cache(pipe, ids)) < tolerance


def test_the_filler_arm_receiver_prompt_starts_where_the_real_arms_does():
    pipe, recorder, real_recorder, _lengths = run_real_then_filler("qwen", torch.float32, "filler_a", D2)
    for hop in (1, 2):
        assert recorder.hops[hop]["injected_len"] == real_recorder.hops[hop]["injected_len"]
        assert recorder.hops[hop]["prompt_ids"] == real_recorder.hops[hop]["prompt_ids"]


def test_with_d3_the_mistral_filler_carries_the_only_bos_and_the_prompt_none():
    pipe, recorder, _real, _lengths = run_real_then_filler("mistral", torch.float32, "filler_a", D2_D3)
    bos = pipe.tokenizer.bos_token_id
    for hop in (1, 2):
        assert recorder.hops[hop]["prompt_ids"][0] != bos
        assert filler_token_ids(pipe.tokenizer, "filler_a", recorder.hops[hop]["injected_len"])[0] == bos


def test_the_pipeline_records_the_cache_length_each_receiver_was_handed():
    model = tiny_model()
    pipe = build_probe_pipeline(model, TemplateTokenizer("qwen"), ARM_CONFIGS["real"], switches=D2)
    recorder = HopCaches(pipe)
    recorder.install()
    try:
        pipe.run(fake_question(0))
    finally:
        recorder.uninstall()
    assert pipe.last_run_relay_lens == [None, recorder.hops[1]["injected_len"], recorder.hops[2]["injected_len"]]
    assert real_cache_lengths({"hop_records": recorder.hops}) == pipe.last_run_relay_lens


def test_the_none_arm_records_no_cache_lengths():
    model = tiny_model()
    pipe = build_probe_pipeline(model, TemplateTokenizer("qwen"), ARM_CONFIGS["none"], switches=D2)
    pipe.run(fake_question(0))
    assert pipe.last_run_relay_lens == [None, None, None]


def test_the_filler_audit_log_names_the_length():
    pipe, _recorder, _real, lengths = run_real_then_filler("qwen", torch.float32, "filler_b", D2)
    logs = {log["agent_idx"]: log for log in pipe.last_run_audit_logs}
    assert logs[1]["filler_len"] == lengths[1] and logs[1]["mode"] == "filler_b"


def test_a_filler_arm_without_lengths_is_refused_at_run_time():
    model = tiny_model()
    pipe = build_probe_pipeline(model, TemplateTokenizer("qwen"), FILLER_CONFIGS["filler_a"], switches=D2)
    with pytest.raises(ValueError, match="no real-arm cache length"):
        pipe.run(fake_question(0))


def test_a_filler_arm_is_refused_without_the_switch_and_on_other_bases():
    model = tiny_model()
    with pytest.raises(ValueError, match="--fix_d2"):
        build_probe_pipeline(model, TemplateTokenizer("qwen"), "A_nopass_audit_filler_a", switches=ProtocolSwitches())
    with pytest.raises(ValueError, match="uncompressed chain"):
        build_probe_pipeline(model, TemplateTokenizer("qwen"), "D_audit_filler_a", switches=D2)


# ── the evaluator ───────────────────────────────────────────────────────────

DATA = [{"question": fake_question(i), "answer": "Paris"} for i in range(3)]
FILLER_RUN = ["A_nopass", "A_nopass_audit_filler_a", "A_nopass_audit_filler_b"]


def run_tiny_experiment(tmp_path, switches, configs, dtype=torch.float32):
    evaluator = Evaluator(tiny_model(dtype=dtype), TemplateTokenizer("qwen"), device="cpu", switches=switches)
    return evaluator.run_experiment(DATA, None, configs_to_run=configs, n_samples=2, output_dir=str(tmp_path),
                                    dataset_name="hotpotqa", greedy=True)


@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
def test_the_evaluator_gives_each_filler_arm_the_real_arms_lengths(tmp_path, dtype_name):
    results = run_tiny_experiment(tmp_path, D2, FILLER_RUN, DTYPES[dtype_name])
    for arm in ("A_nopass_audit_filler_a", "A_nopass_audit_filler_b"):
        for real, filler in zip(results["A_nopass"]["per_sample"], results[arm]["per_sample"]):
            assert real["relay_cache_lens"][0] is None
            assert filler["relay_cache_lens"] == real["relay_cache_lens"]
            assert [log["filler_len"] for log in filler["audit_logs"]] == real["relay_cache_lens"][1:]


def test_relay_cache_lengths_are_saved_only_with_the_switch_on(tmp_path):
    on = run_tiny_experiment(tmp_path / "on", D2, ["A_nopass"])
    off = run_tiny_experiment(tmp_path / "off", ProtocolSwitches(), ["A_nopass"])
    assert all("relay_cache_lens" in sample for sample in on["A_nopass"]["per_sample"])
    assert all("relay_cache_lens" not in sample for sample in off["A_nopass"]["per_sample"])


def test_a_filler_arm_listed_before_its_real_arm_is_refused(tmp_path):
    with pytest.raises(ValueError, match="to run first"):
        run_tiny_experiment(tmp_path, D2, ["A_nopass_audit_filler_a", "A_nopass"])


def test_a_question_without_a_real_arm_length_is_recorded_as_skipped(tmp_path):
    evaluator = Evaluator(tiny_model(), TemplateTokenizer("qwen"), device="cpu", switches=D2)
    cells = {"A_nopass": {"per_sample": [{"idx": 0, "relay_cache_lens": [None, 5, 9]}]}}
    with pytest.raises(Exception) as caught:
        evaluator._filler_lengths_for(cells, "A_nopass_audit_filler_a", 1)
    assert "no cache length recorded by the real arm A_nopass" in str(caught.value)
    assert evaluator._filler_lengths_for(cells, "A_nopass_audit_filler_a", 0) == [None, 5, 9]


def test_the_skipped_file_lists_a_filler_question_the_real_arm_could_not_size(tmp_path):
    evaluator = Evaluator(tiny_model(), TemplateTokenizer("qwen"), device="cpu", switches=D2)

    original = Evaluator._filler_lengths_for

    def refuse_question_one(all_results, cfg_name, idx):
        if idx == 1:
            return original(all_results, cfg_name, 99)
        return original(all_results, cfg_name, idx)

    Evaluator._filler_lengths_for = staticmethod(refuse_question_one)
    try:
        evaluator.run_experiment(DATA, None, configs_to_run=FILLER_RUN[:2], n_samples=2, output_dir=str(tmp_path),
                                 dataset_name="hotpotqa", greedy=True)
    finally:
        Evaluator._filler_lengths_for = staticmethod(original)
    report = json.loads((tmp_path / "skipped_questions.json").read_text(encoding="utf-8"))
    cell = report["configs"]["A_nopass_audit_filler_a"]
    assert cell["n_skipped"] == 1 and cell["skipped"][0]["idx"] == 1
    assert "real arm A_nopass" in cell["skipped"][0]["reason"]
