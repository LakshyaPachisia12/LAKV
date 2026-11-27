"""B1 step 1, the pure parts (lakv/b1.py and the pool's id sidecar): no model, no GPU.

Checked: config-name splitting, the run order rule, decode-then-encode of a stream, the stream of a hop, the two-channel
eligibility rule, the donor record (determinism, sharing, save and load), and the pool sidecar with and without hop2_only.
"""

import random
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import VOCAB, RoundTripTokenizer  # noqa: E402
from lakv.b1 import (  # noqa: E402
    DonorRecordStore,
    RecordedDonorSource,
    build_donor_record,
    check_b1_order,
    donor_rng,
    first_unavailable,
    hop_stream_ids,
    restream_ids,
    split_text_stream,
    two_channel_eligible,
    within_tolerance,
)
from lakv.causal_audit import DiskKVAuditPool, DonorUnavailable  # noqa: E402


def tiny_kv(length, fill=1.0):
    key = torch.full((1, 2, length, 4), fill)
    return tuple((key.clone(), key.clone()) for _ in range(2))


def test_split_text_stream_names():
    assert split_text_stream("A_nopass_text") == ("A_nopass", True)
    assert split_text_stream("A_nopass_text_audit_length_matched") == ("A_nopass_audit_length_matched", True)
    assert split_text_stream("A_nopass") == ("A_nopass", False)
    assert split_text_stream("A_nopass_audit_length_matched") == ("A_nopass_audit_length_matched", False)


def test_text_agent_is_not_a_text_stream_arm():
    assert split_text_stream("text_agent") == ("text_agent", False)


def test_order_check_wants_the_real_cache_arm_first():
    check_b1_order(["A_nopass", "A_nopass_text", "A_nopass_audit_length_matched", "A_nopass_text_audit_length_matched"], [])
    with pytest.raises(ValueError):
        check_b1_order(["A_nopass_text_audit_length_matched", "A_nopass"], [])


def test_order_check_counts_arms_already_run():
    check_b1_order(["A_nopass_text_audit_length_matched"], ["A_nopass"])


@pytest.mark.parametrize("style", ["qwen", "mistral"])
def test_restream_is_the_identity_for_the_round_trip_tokenizer(style):
    tokenizer = RoundTripTokenizer(style)
    rng = random.Random(3)
    ids = [rng.randrange(VOCAB) for _ in range(80)]
    assert restream_ids(tokenizer, ids) == ids


def test_restream_changes_ids_when_the_tokenizer_is_lossy():
    class DroppingTokenizer(RoundTripTokenizer):
        def __call__(self, text, return_tensors=None, add_special_tokens=False):
            return {"input_ids": super().__call__(text)["input_ids"][:-1]}

    ids = [20, 21, 22, 23]
    assert restream_ids(DroppingTokenizer("qwen"), ids) == ids[:-1]


def test_hop_stream_is_the_earlier_turns_with_stop_tokens():
    trace = {0: {"prompt_ids": [1, 20, 21], "gen_ids": [30, 31]}, 1: {"prompt_ids": [22], "gen_ids": [32]}}
    assert hop_stream_ids(trace, 1, [2], 2) == [1, 20, 21, 30, 31, 2]
    assert hop_stream_ids(trace, 2, [2], 2) == [1, 20, 21, 30, 31, 2, 22, 32, 2]
    assert hop_stream_ids(trace, 0, [2], 2) == []


def test_within_tolerance_is_relative_to_the_target():
    assert within_tolerance(105, 100, 0.05)
    assert not within_tolerance(106, 100, 0.05)
    assert within_tolerance(95, 100, 0.05)


def entries():
    return [
        {"key": "q0", "len": 100, "text_len": 90, "order": 0},
        {"key": "q1", "len": 102, "text_len": 120, "order": 1},   # cache fits, text does not
        {"key": "q2", "len": 130, "text_len": 91, "order": 2},    # text fits, cache does not
        {"key": "q3", "len": 103, "text_len": 92, "order": 3},    # both fit
        {"key": "q4", "len": 99, "text_len": 88, "order": 4},     # both fit
    ]


def test_eligible_donors_fit_in_both_channels_and_are_not_the_question():
    found = two_channel_eligible(entries(), "q4", 100, 90)
    assert [e["key"] for e in found] == ["q0", "q3"]


def test_eligibility_needs_text_lengths():
    with pytest.raises(ValueError):
        two_channel_eligible([{"key": "a", "len": 5, "order": 0}], "x", 5, 5)


class FakePool:
    def __init__(self, hop_entries):
        self.hop_entries = hop_entries

    def entries(self, hop):
        return list(self.hop_entries.get(hop, []))


def test_donor_record_is_deterministic_and_has_one_donor_per_hop():
    pool = FakePool({1: entries(), 2: entries()})
    targets = {1: (100, 90), 2: (100, 90)}
    first = build_donor_record(pool, "qX", targets, 7)
    again = build_donor_record(pool, "qX", targets, 7)
    assert first == again
    assert set(first) == {1, 2}
    assert first[1]["key"] in ("q0", "q3", "q4")
    assert first[1]["n_eligible"] == 3


def test_donor_draw_depends_on_question_hop_and_seed():
    draws = {donor_rng(7, "qX", 1).random(), donor_rng(7, "qY", 1).random(), donor_rng(7, "qX", 2).random(),
             donor_rng(8, "qX", 1).random()}
    assert len(draws) == 4


def test_record_marks_a_hop_without_donor():
    pool = FakePool({1: entries(), 2: []})
    record = build_donor_record(pool, "qX", {1: (100, 90), 2: (100, 90)}, 7)
    assert "unavailable" in record[2]
    assert "hop 2" in first_unavailable(record)
    assert first_unavailable({1: record[1]}) is None


def test_store_builds_once_and_the_second_arm_gets_the_same_record(tmp_path):
    pool = FakePool({1: entries()})
    store = DonorRecordStore()
    first = store.get_or_build(pool, "qX", {1: (100, 90)}, 7)
    pool.hop_entries = {1: []}   # a second build would now find nothing
    second = store.get_or_build(pool, "qX", {1: (100, 90)}, 7)
    assert second is first
    path = tmp_path / "b1_donors.json"
    store.save(path)
    loaded = DonorRecordStore.load(path)
    assert loaded.records["qX"] == store.records["qX"]


def make_pool(tmp_path, hop2_only):
    pool = DiskKVAuditPool(tmp_path / "pool", hop2_only=hop2_only)
    pool.add(1, "qa", tiny_kv(5), "question a", stream_ids=[1, 2, 3, 4, 5], text_len=4)
    pool.add(2, "qa", tiny_kv(9), "question a", stream_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9], text_len=8)
    pool.mark_complete()
    return pool


@pytest.mark.parametrize("hop2_only", [False, True])
def test_pool_keeps_stream_ids_and_text_lengths(tmp_path, hop2_only):
    pool = make_pool(tmp_path, hop2_only)
    assert [e["text_len"] for e in pool.entries(1)] == [4]
    assert pool.load_entry_ids(1, pool.entries(1)[0]["order"]) == [1, 2, 3, 4, 5]
    assert pool.load_entry_ids(2, pool.entries(2)[0]["order"]) == [1, 2, 3, 4, 5, 6, 7, 8, 9]


@pytest.mark.parametrize("hop2_only", [False, True])
def test_pool_entry_cache_matches_its_ids_length(tmp_path, hop2_only):
    pool = make_pool(tmp_path, hop2_only)
    kv = pool.load_entry_kv(1, pool.entries(1)[0]["order"], "cpu")
    assert int(kv[0][0].shape[2]) == 5


def test_pool_without_ids_refuses_to_give_them(tmp_path):
    pool = DiskKVAuditPool(tmp_path / "plain")
    pool.add(1, "qa", tiny_kv(5), "question a")
    with pytest.raises(KeyError):
        pool.load_entry_ids(1, 0)


def test_recorded_source_returns_the_recorded_donor(tmp_path):
    pool = make_pool(tmp_path, False)
    source = RecordedDonorSource(pool)

    class Holder:
        b1_donor = {1: {"order": pool.entries(1)[0]["order"], "key": "qa", "n_eligible": 1, "pool_size": 1}}

    kv, info = source.fetch(1, "qX", tiny_kv(5), pipeline=Holder())
    assert int(kv[0][0].shape[2]) == 5
    assert info["donor_question_key"] == "qa"
    assert info["handling"] == "shared_donor_record"


def test_recorded_source_without_a_record_is_unavailable(tmp_path):
    source = RecordedDonorSource(make_pool(tmp_path, False))
    with pytest.raises(DonorUnavailable):
        source.fetch(1, "qX", tiny_kv(5), pipeline=None)


def test_recorded_source_passes_on_an_unavailable_hop(tmp_path):
    source = RecordedDonorSource(make_pool(tmp_path, False))

    class Holder:
        b1_donor = {1: {"unavailable": "none fits"}}

    with pytest.raises(DonorUnavailable):
        source.fetch(1, "qX", tiny_kv(5), pipeline=Holder())


# ---- the stream check (harness/b1_stream_check.py) ----

from harness.b1_stream_check import check_stream, first_difference, synthetic_stream  # noqa: E402


def test_first_difference_names_the_position_or_minus_one():
    assert first_difference([1, 2, 3], [1, 2, 3]) == {"at": -1, "matched": 3}
    assert first_difference([1, 2, 3], [1, 9, 3]) == {"at": 1, "matched": 1}
    assert first_difference([1, 2], [1, 2, 3]) == {"at": 2, "matched": 2}


def test_check_stream_reports_an_identical_round_trip():
    report = check_stream(RoundTripTokenizer("qwen"), [20, 21, 22, 301, 23])
    assert report["identical"] and report["length_difference"] == 0


def test_check_stream_reports_a_lossy_round_trip():
    class DroppingTokenizer(RoundTripTokenizer):
        def __call__(self, text, return_tensors=None, add_special_tokens=False):
            return {"input_ids": super().__call__(text)["input_ids"][:-1]}

    report = check_stream(DroppingTokenizer("qwen"), [20, 21, 22])
    assert not report["identical"] and report["length_difference"] == -1
    assert report["first_difference"]["at"] == 2


@pytest.mark.parametrize("capped", [False, True])
@pytest.mark.parametrize("style", ["qwen", "mistral"])
def test_synthetic_stream_has_one_stop_token_per_turn_and_one_bos(style, capped):
    from arm_parity_fakes import STOP_IDS, fake_question
    from harness.arm_parity import make_tiny_model
    from lakv.evaluator import Evaluator
    from lakv.protocol import ProtocolSwitches

    tokenizer = RoundTripTokenizer(style)
    evaluator = Evaluator(make_tiny_model(VOCAB, STOP_IDS[style]), tokenizer, device="cpu",
                          switches=ProtocolSwitches(fix_d3=True, b1=True))
    chain_pipe, _kind = evaluator._build_pipeline("A_nopass", None, dataset="hotpotqa", greedy=True)
    stream = synthetic_stream(chain_pipe, fake_question(1), ["first turn text here", "second turn text here"], capped)
    assert stream[-1] == tokenizer.eos_token_id
    if tokenizer.bos_token_id is not None:
        assert stream.count(tokenizer.bos_token_id) == 1 and stream[0] == tokenizer.bos_token_id
    assert check_stream(tokenizer, stream)["identical"]


def test_run_metadata_describes_a_text_stream_arm_like_its_chain_and_names_the_channel():
    from lakv.run_metadata import decoding_for_config

    cache = decoding_for_config("A_nopass_audit_length_matched")
    text = decoding_for_config("A_nopass_text_audit_length_matched")
    assert "error" not in text and text["relay_channel"] == "text_stream"
    assert text["audit_mode"] == "length_matched" and text["receiver_sees_passages"] is False
    assert text["repetition_penalty"] == cache["repetition_penalty"]
    assert "relay_channel" not in cache and "relay_channel" not in decoding_for_config("A_nopass")
