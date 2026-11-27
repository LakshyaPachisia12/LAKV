"""B1 step 1 through Evaluator.run_experiment on the tiny random-weight model (CPU): the four arms in one run.

Checked: the run completes, the pool holds stream ids, the shared donor record is written, the wrong cache arm and the wrong text arm
carry the same donor for every question both scored, both skip the same questions, the text arms relay no cache, and a run
without --b1 refuses the text arms and does not write a donor record.
"""

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, RoundTripTokenizer, fake_question  # noqa: E402
from harness.arm_parity import force_stop_at_step, make_tiny_model  # noqa: E402
from lakv.evaluator import Evaluator  # noqa: E402
from lakv.protocol import ProtocolSwitches  # noqa: E402

REAL = "A_nopass"
TEXT = "A_nopass_text"
WRONG_CACHE = "A_nopass_audit_length_matched"
WRONG_TEXT = "A_nopass_text_audit_length_matched"
ARMS = [REAL, TEXT, WRONG_CACHE, WRONG_TEXT]


def same_length_question(index):
    return fake_question(1).replace("1", str(index))


DATA = [{"question": same_length_question(i), "answer": "Paris"} for i in range(2, 10)]


def run(tmp_path, dtype, switches, configs=ARMS, n_samples=3):
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    force_stop_at_step(model, STOP_IDS["qwen"][0], 6)
    evaluator = Evaluator(model.to(dtype), RoundTripTokenizer("qwen"), device="cpu", switches=switches)
    return evaluator.run_experiment(
        DATA, None, configs_to_run=list(configs), n_samples=n_samples, output_dir=str(tmp_path / "out"),
        dataset_name="hotpotqa", greedy=True, length_matched_pool_size=5, donor_pool_dir=str(tmp_path / "pools"))


def scored(results, arm):
    return {s["idx"]: s for s in results[arm]["per_sample"] if not s.get("skipped")}


@pytest.fixture(scope="module", params=[torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def b1_run(request, tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("b1_run")
    results = run(tmp_path, request.param, ProtocolSwitches(fix_d3=True, b1=True))
    return tmp_path, results


def test_every_arm_runs_and_the_real_arms_score_every_question(b1_run):
    _tmp, results = b1_run
    assert sorted(results) == sorted(ARMS)
    assert len(scored(results, REAL)) == 3 and len(scored(results, TEXT)) == 3


def test_the_pool_holds_stream_ids(b1_run):
    tmp_path, _results = b1_run
    index = json.loads(next((tmp_path / "pools").rglob("index.json")).read_text(encoding="utf-8"))["index"]
    assert all("ids_path" in entry and "text_len" in entry for entries in index.values() for entry in entries)


def test_the_shared_donor_record_is_written_for_the_scored_questions(b1_run):
    tmp_path, results = b1_run
    record = json.loads((tmp_path / "out" / "b1_donors.json").read_text(encoding="utf-8"))
    assert len(record) >= len(scored(results, WRONG_TEXT)) >= 1
    for per_hop in record.values():
        assert set(per_hop) == {"1", "2"}


def test_the_two_wrong_arms_score_the_same_questions_with_the_same_donors(b1_run):
    _tmp, results = b1_run
    cache_arm, text_arm = scored(results, WRONG_CACHE), scored(results, WRONG_TEXT)
    assert sorted(cache_arm) == sorted(text_arm) and len(cache_arm) >= 1
    for idx in cache_arm:
        cache_donors = [log["donor_pool_order"] for log in cache_arm[idx]["audit_logs"] if not log.get("skipped")]
        text_donors = [log["donor_pool_order"] for log in text_arm[idx]["audit_logs"] if not log.get("skipped")]
        assert cache_donors == text_donors and len(cache_donors) == 2


def test_the_text_arms_record_the_stream_they_were_given(b1_run):
    _tmp, results = b1_run
    for arm in (TEXT, WRONG_TEXT):
        for sample in scored(results, arm).values():
            assert sorted(sample["b1_relay"]) == [1, 2]
            assert sample["b1_relay"][1]["text_len"] > 0


def test_the_real_text_arm_is_given_the_same_stream_length_as_the_real_cache_arm_at_hop_1(b1_run):
    _tmp, results = b1_run
    cache_arm, text_arm = scored(results, REAL), scored(results, TEXT)
    for idx in cache_arm:
        assert cache_arm[idx]["b1_relay"][1]["cache_len"] == text_arm[idx]["b1_relay"][1]["cache_len"]


def test_without_b1_the_text_arms_are_refused_and_no_record_is_written(tmp_path):
    with pytest.raises(ValueError, match="--b1"):
        run(tmp_path, torch.float32, ProtocolSwitches(fix_d3=True), configs=[REAL, TEXT])
    assert not (tmp_path / "out" / "b1_donors.json").exists()


def test_a_wrong_arm_before_the_real_cache_arm_is_refused(tmp_path):
    with pytest.raises(ValueError, match="put it first"):
        run(tmp_path, torch.float32, ProtocolSwitches(fix_d3=True, b1=True), configs=[WRONG_TEXT, REAL])
