"""B1 step 1 on the tiny random-weight model (CPU, fp32 and bf16): the text-stream relay and the shared donor record.

Checked:
- the stream a receiver is given (pool sidecar, last_run_b1) is the D3 stream of the earlier turns;
- the real text-stream arm gives the receiver NO cache and, as its input, decode-then-encode of that stream plus its own prompt;
- the wrong cache arm and the wrong text arm read the same donor (same pool entry) from the shared record;
- the evaluator builds the record from the real cache arm's lengths and skips a question with no donor in both channels;
- the arms are refused without --b1 / --fix_d3, and with anything but the uncompressed chain.
"""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, RoundTripTokenizer, fake_question  # noqa: E402
from harness.arm_parity import HopCaches, force_stop_at_step, make_tiny_model  # noqa: E402
from lakv.anchor_table import question_key  # noqa: E402
from lakv.b1 import DonorRecordStore, RecordedDonorSource, hop_stream_ids, restream_ids  # noqa: E402
from lakv.causal_audit import DiskKVAuditPool, DonorUnavailable  # noqa: E402
from lakv.evaluator import Evaluator  # noqa: E402
from lakv.protocol import ProtocolSwitches, strip_leading_bos  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
BUDGET = 12
REAL = "A_nopass"
TEXT = "A_nopass_text"
WRONG_CACHE = "A_nopass_audit_length_matched"
WRONG_TEXT = "A_nopass_text_audit_length_matched"


def same_length_question(index):
    """Questions of exactly the same length (only one digit differs), so every pool entry fits every target."""
    return fake_question(1).replace("1", str(index))


def tiny_model(style, dtype):
    model = make_tiny_model(VOCAB, STOP_IDS[style])
    force_stop_at_step(model, STOP_IDS[style][0], 6)
    return model.to(dtype)


def switches(**changes):
    return ProtocolSwitches(fix_d3=True, b1=True, **changes)


def build(model, tokenizer, cfg_name, pool=None, switches_in=None, record_pool=None):
    evaluator = Evaluator(model, tokenizer, device="cpu", switches=switches_in or switches())
    sources = None
    if pool is not None:
        sources = {("A_nopass", "length_matched"): RecordedDonorSource(pool)}
    pipe, _kind = evaluator._build_pipeline(cfg_name, None, dataset="hotpotqa", greedy=True, donor_sources=sources,
                                            record_audit_pool=record_pool)
    pipe.config.generation_kwargs = dict(pipe.config.generation_kwargs, do_sample=False, repetition_penalty=1.05)
    pipe.config.intermediate_max_new_tokens = BUDGET
    pipe.config.final_max_new_tokens = BUDGET
    return evaluator, pipe


def run_recorded(pipe, question):
    recorder = HopCaches(pipe)
    recorder.install()
    try:
        pipe.run(question)
    finally:
        recorder.uninstall()
    return recorder


def build_pool(tmp_path, model, tokenizer, n_questions):
    pool = DiskKVAuditPool(tmp_path / "pool")
    _evaluator, pipe = build(model, tokenizer, REAL, record_pool=pool)
    for index in range(2, 2 + n_questions):
        pipe.run(same_length_question(index))
    pool.mark_complete()
    return pool


@pytest.fixture(params=["fp32", "bf16"])
def dtype_name(request):
    return request.param


@pytest.fixture(params=["qwen", "mistral"])
def style(request):
    return request.param


def test_the_pool_sidecar_holds_the_d3_stream_of_each_cache(tmp_path, style, dtype_name):
    model, tokenizer = tiny_model(style, DTYPES[dtype_name]), RoundTripTokenizer(style)
    pool = build_pool(tmp_path, model, tokenizer, 3)
    for hop in (1, 2):
        for entry in pool.entries(hop):
            ids = pool.load_entry_ids(hop, entry["order"])
            assert len(ids) == entry["len"]
            assert entry["text_len"] == len(restream_ids(tokenizer, ids))


def test_the_real_arm_records_the_stream_lengths_it_hands_on(style, dtype_name):
    model, tokenizer = tiny_model(style, DTYPES[dtype_name]), RoundTripTokenizer(style)
    _evaluator, pipe = build(model, tokenizer, REAL)
    recorder = run_recorded(pipe, same_length_question(2))
    assert sorted(pipe.last_run_b1) == [1, 2]
    for hop in (1, 2):
        assert pipe.last_run_b1[hop]["cache_len"] == recorder.hops[hop]["injected_len"]


def test_the_text_arm_gets_no_cache_and_the_restreamed_text_as_input(style, dtype_name):
    model, tokenizer = tiny_model(style, DTYPES[dtype_name]), RoundTripTokenizer(style)
    _evaluator, real_pipe = build(model, tokenizer, REAL)
    real = run_recorded(real_pipe, same_length_question(2))
    _evaluator, text_pipe = build(model, tokenizer, TEXT)
    text = run_recorded(text_pipe, same_length_question(2))
    assert [hop["injected_len"] for hop in text.hops] == [0, 0, 0]
    assert text.hops[0]["prompt_ids"] == real.hops[0]["prompt_ids"]
    stream = hop_stream_ids({0: real.hops[0]}, 1, real_pipe._eos_ids, tokenizer.eos_token_id)
    expected = restream_ids(tokenizer, stream) + real.hops[1]["prompt_ids"]
    assert text.hops[1]["prompt_ids"] == expected
    assert text_pipe.last_run_b1[1]["cache_len"] == real_pipe.last_run_b1[1]["cache_len"]


def test_the_text_arm_hop2_stream_holds_both_earlier_turns(style):
    model, tokenizer = tiny_model(style, torch.float32), RoundTripTokenizer(style)
    _evaluator, text_pipe = build(model, tokenizer, TEXT)
    text = run_recorded(text_pipe, same_length_question(2))
    trace = text_pipe._run_trace
    stream = hop_stream_ids(trace, 2, text_pipe._eos_ids, tokenizer.eos_token_id)
    restreamed = restream_ids(tokenizer, stream)
    assert text.hops[2]["prompt_ids"][:len(restreamed)] == restreamed
    assert len(text.hops[2]["prompt_ids"]) > len(restreamed)
    assert len(stream) > len(hop_stream_ids(trace, 1, text_pipe._eos_ids, tokenizer.eos_token_id))


def test_a_text_arm_hop_has_one_bos_only_at_the_start(dtype_name):
    model, tokenizer = tiny_model("mistral", DTYPES[dtype_name]), RoundTripTokenizer("mistral")
    _evaluator, text_pipe = build(model, tokenizer, TEXT)
    text = run_recorded(text_pipe, same_length_question(2))
    bos = tokenizer.bos_token_id
    for hop in text.hops:
        assert hop["prompt_ids"][0] == bos
        assert bos not in hop["prompt_ids"][1:]


def record_for(pool, pipe_real, question):
    """A donor record that picks the first entry of the pool that is not the question itself."""
    key = question_key(question)
    record = {}
    for hop in (1, 2):
        entry = [e for e in pool.entries(hop) if e["key"] != key][0]
        target = pipe_real.last_run_b1[hop]
        record[hop] = {"order": entry["order"], "key": entry["key"], "donor_cache_len": entry["len"],
                       "donor_text_len": entry["text_len"], "target_cache_len": target["cache_len"],
                       "target_text_len": target["text_len"], "n_eligible": 1, "pool_size": len(pool.entries(hop)),
                       "donor_question": entry["text"]}
    return record


def test_wrong_cache_and_wrong_text_use_the_same_donor(tmp_path, style, dtype_name):
    model, tokenizer = tiny_model(style, DTYPES[dtype_name]), RoundTripTokenizer(style)
    pool = build_pool(tmp_path, model, tokenizer, 3)
    question = same_length_question(7)
    _evaluator, real_pipe = build(model, tokenizer, REAL)
    run_recorded(real_pipe, question)
    record = record_for(pool, real_pipe, question)

    _evaluator, cache_pipe = build(model, tokenizer, WRONG_CACHE, pool)
    cache_pipe.b1_donor = record
    cache_run = run_recorded(cache_pipe, question)
    _evaluator, text_pipe = build(model, tokenizer, WRONG_TEXT, pool)
    text_pipe.donor_source = RecordedDonorSource(pool)
    text_pipe.b1_donor = record
    text_run = run_recorded(text_pipe, question)

    cache_log = [entry for entry in cache_pipe.last_run_audit_logs if not entry.get("skipped")]
    text_log = [entry for entry in text_pipe.last_run_audit_logs if not entry.get("skipped")]
    assert [e["donor_pool_order"] for e in cache_log] == [e["donor_pool_order"] for e in text_log]
    assert [e["donor_pool_order"] for e in text_log] == [record[1]["order"], record[2]["order"]]
    donor_ids = pool.load_entry_ids(1, record[1]["order"])
    assert text_run.hops[1]["prompt_ids"][:len(donor_ids)] == restream_ids(tokenizer, donor_ids)
    assert text_run.hops[1]["injected_len"] == 0
    assert cache_run.hops[1]["injected_len"] == record[1]["donor_cache_len"]


def test_the_wrong_text_arm_without_a_record_is_unavailable(tmp_path):
    model, tokenizer = tiny_model("qwen", torch.float32), RoundTripTokenizer("qwen")
    pool = build_pool(tmp_path, model, tokenizer, 2)
    _evaluator, text_pipe = build(model, tokenizer, WRONG_TEXT, pool)
    text_pipe.donor_source = RecordedDonorSource(pool)
    with pytest.raises(DonorUnavailable):
        text_pipe.run(same_length_question(7))


def test_the_evaluator_builds_the_shared_record_from_the_real_arms_lengths(tmp_path):
    model, tokenizer = tiny_model("qwen", torch.float32), RoundTripTokenizer("qwen")
    pool = build_pool(tmp_path, model, tokenizer, 4)
    evaluator, real_pipe = build(model, tokenizer, REAL)
    question = same_length_question(7)
    run_recorded(real_pipe, question)
    all_results = {REAL: {"per_sample": [{"idx": 0, "b1_relay": dict(real_pipe.last_run_b1)}]}}
    sources = {("A_nopass", "length_matched"): RecordedDonorSource(pool)}
    store = DonorRecordStore()
    first = evaluator._b1_donor_for(all_results, WRONG_CACHE, question, 0, sources, store)
    second = evaluator._b1_donor_for(all_results, WRONG_TEXT, question, 0, sources, store)
    assert first is second
    assert sorted(first) == [1, 2]
    assert first[1]["key"] != question_key(question)


def test_a_question_with_no_donor_in_both_channels_is_unavailable(tmp_path):
    model, tokenizer = tiny_model("qwen", torch.float32), RoundTripTokenizer("qwen")
    pool = build_pool(tmp_path, model, tokenizer, 3)
    evaluator, _pipe = build(model, tokenizer, REAL)
    relay = {1: {"cache_len": 5000, "text_len": 5000}, 2: {"cache_len": 6000, "text_len": 6000}}
    all_results = {REAL: {"per_sample": [{"idx": 0, "b1_relay": relay}]}}
    sources = {("A_nopass", "length_matched"): RecordedDonorSource(pool)}
    with pytest.raises(DonorUnavailable):
        evaluator._b1_donor_for(all_results, WRONG_TEXT, same_length_question(7), 0, sources, DonorRecordStore())


def test_the_evaluator_needs_the_real_arms_lengths_first(tmp_path):
    model, tokenizer = tiny_model("qwen", torch.float32), RoundTripTokenizer("qwen")
    pool = build_pool(tmp_path, model, tokenizer, 2)
    evaluator, _pipe = build(model, tokenizer, REAL)
    sources = {("A_nopass", "length_matched"): RecordedDonorSource(pool)}
    with pytest.raises(DonorUnavailable):
        evaluator._b1_donor_for({}, WRONG_TEXT, same_length_question(7), 0, sources, DonorRecordStore())


def test_text_arms_are_refused_without_b1():
    model, tokenizer = tiny_model("qwen", torch.float32), RoundTripTokenizer("qwen")
    with pytest.raises(ValueError, match="--b1"):
        build(model, tokenizer, TEXT, switches_in=ProtocolSwitches(fix_d3=True))


def test_b1_is_refused_without_fix_d3():
    model, tokenizer = tiny_model("qwen", torch.float32), RoundTripTokenizer("qwen")
    with pytest.raises(ValueError, match="fix_d3"):
        build(model, tokenizer, REAL, switches_in=ProtocolSwitches(b1=True))


@pytest.mark.parametrize("cfg_name", ["B_int8_text", "D_text"])
def test_text_arms_exist_only_for_the_uncompressed_chain(cfg_name):
    model, tokenizer = tiny_model("qwen", torch.float32), RoundTripTokenizer("qwen")
    with pytest.raises(ValueError):
        build(model, tokenizer, cfg_name)


def test_the_text_arm_does_not_use_the_pool_prepass_cache_of_the_real_arm(tmp_path):
    model, tokenizer = tiny_model("qwen", torch.float32), RoundTripTokenizer("qwen")
    pool = build_pool(tmp_path, model, tokenizer, 2)
    _evaluator, text_pipe = build(model, tokenizer, TEXT)
    text = run_recorded(text_pipe, same_length_question(7))
    assert strip_leading_bos(text.hops[0]["prompt_ids"], None) == text.hops[0]["prompt_ids"]
    assert pool.size(1) == 2
