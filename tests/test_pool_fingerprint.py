"""lakv/pool_fingerprint.py and its use in Evaluator._build_donor_sources: a length-matched pool is reused only when it was
built for the same setup. Tiny random-weight model on CPU, fp32 and bf16; no real weights, nothing downloaded."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, TemplateTokenizer, fake_question  # noqa: E402
from harness.arm_parity import force_stop_at_step, make_tiny_model  # noqa: E402
from lakv.evaluator import Evaluator  # noqa: E402
from lakv.pool_fingerprint import (  # noqa: E402
    FINGERPRINT_NAME,
    PoolFingerprintError,
    build_fingerprint,
    check_pool_fingerprint,
    differs_only_in_donor_count,
    digest_texts,
    fingerprint_differences,
    read_fingerprint,
    tokenizer_summary,
    write_fingerprint,
)
from lakv.protocol import ProtocolSwitches  # noqa: E402

CONFIG = "A_nopass_audit_length_matched"
DATA = [{"question": fake_question(i), "answer": "Paris"} for i in range(8)]


# ── the module ──────────────────────────────────────────────────────────────

def test_digest_texts_is_stable_and_depends_on_every_text_and_their_order():
    assert digest_texts(["a", "b"]) == digest_texts(["a", "b"])
    assert digest_texts(["a", "b"]) != digest_texts(["b", "a"])
    assert digest_texts(["ab"]) != digest_texts(["a", "b"])
    assert digest_texts([]) != digest_texts([""])


def test_tokenizer_summary_names_the_tokenizer_and_hashes_the_chat_template():
    tokenizer = TemplateTokenizer("mistral")
    summary = tokenizer_summary(tokenizer)
    assert summary["class"] == "TemplateTokenizer" and summary["bos_token_id"] == 1
    assert summary["size"] == VOCAB and summary["chat_template_digest"] is None
    tokenizer.chat_template = "{{ messages }}"
    assert tokenizer_summary(tokenizer)["chat_template_digest"] == digest_texts(["{{ messages }}"])


def pipeline_config(penalty=1.0, prompts=("p0", "p1", "p2")):
    return SimpleNamespace(generation_kwargs={"repetition_penalty": penalty, "do_sample": False},
                           intermediate_max_new_tokens=512, system_prompts=list(prompts))


def fingerprint(**changes):
    arguments = dict(model=SimpleNamespace(config=SimpleNamespace(_name_or_path="m"), dtype=torch.float32),
                     tokenizer=TemplateTokenizer("qwen"), dataset_name="hotpotqa", pool_key="A_nopass",
                     pipeline_config=pipeline_config(), switches=ProtocolSwitches(),
                     held_out_questions=["q1", "q2"], n_donors=100)
    arguments.update(changes)
    return build_fingerprint(**arguments)


def test_the_fingerprint_names_what_the_pool_was_built_from():
    found = fingerprint()
    assert found["model"] == "m" and found["dtype"] == "torch.float32" and found["dataset"] == "hotpotqa"
    assert found["repetition_penalty"] == 1.0 and found["n_donors"] == 100
    assert found["switches"] == {"fix_d3": False, "fix_d1_hop0": False, "fix_d1_receivers": False, "fix_d4": False}


@pytest.mark.parametrize("change", [
    {"pipeline_config": pipeline_config(penalty=1.05)},
    {"pipeline_config": pipeline_config(prompts=("p0", "other", "p2"))},
    {"switches": ProtocolSwitches(fix_d3=True)},
    {"switches": ProtocolSwitches(fix_d1_hop0=True)},
    {"switches": ProtocolSwitches(fix_d1_receivers=True)},
    {"switches": ProtocolSwitches(fix_d4=True)},
    {"model": SimpleNamespace(config=SimpleNamespace(_name_or_path="other"), dtype=torch.float32)},
    {"model": SimpleNamespace(config=SimpleNamespace(_name_or_path="m"), dtype=torch.bfloat16)},
    {"tokenizer": TemplateTokenizer("mistral")},
    {"dataset_name": "2wikimultihopqa"},
    {"pool_key": "A"},
    {"held_out_questions": ["q1", "q3"]},
    {"n_donors": 50},
])
def test_each_of_these_changes_the_fingerprint(change):
    assert fingerprint(**change) != fingerprint()


@pytest.mark.parametrize("switches", [ProtocolSwitches(fix_d2=True), ProtocolSwitches(fix_d11=True),
                                      ProtocolSwitches(report_d9=True)])
def test_switches_that_do_not_change_a_chains_tokens_leave_the_fingerprint_alone(switches):
    assert fingerprint(switches=switches) == fingerprint()


def test_write_and_read_round_trip_and_a_missing_file_reads_as_none(tmp_path):
    assert read_fingerprint(tmp_path) is None
    write_fingerprint(tmp_path, fingerprint())
    assert (tmp_path / FINGERPRINT_NAME).exists()
    assert read_fingerprint(tmp_path) == fingerprint()


def test_fingerprint_differences_name_each_field_and_nested_field():
    other = fingerprint(switches=ProtocolSwitches(fix_d3=True), n_donors=50)
    lines = fingerprint_differences(fingerprint(), other)
    assert any(line.startswith("switches.fix_d3:") for line in lines)
    assert any(line.startswith("n_donors:") and "100" in line and "50" in line for line in lines)
    assert fingerprint_differences(fingerprint(), fingerprint()) == []


def test_differs_only_in_donor_count():
    assert differs_only_in_donor_count(fingerprint(), fingerprint(n_donors=30))
    assert differs_only_in_donor_count(fingerprint(), fingerprint())
    assert not differs_only_in_donor_count(fingerprint(), fingerprint(n_donors=30, dataset_name="x"))


def test_check_pool_fingerprint_accepts_a_match_and_refuses_a_difference_naming_it(tmp_path):
    write_fingerprint(tmp_path, fingerprint())
    check_pool_fingerprint(tmp_path, fingerprint())
    with pytest.raises(PoolFingerprintError, match="repetition_penalty: this run needs 1.05, the pool has 1.0"):
        check_pool_fingerprint(tmp_path, fingerprint(pipeline_config=pipeline_config(penalty=1.05)))


def test_check_pool_fingerprint_refuses_a_pool_without_one_unless_accepted(tmp_path, capsys):
    with pytest.raises(PoolFingerprintError, match="no fingerprint.json"):
        check_pool_fingerprint(tmp_path, fingerprint())
    check_pool_fingerprint(tmp_path, fingerprint(), accept_unfingerprinted=True)
    assert "WARNING" in capsys.readouterr().out


def test_accepting_an_unfingerprinted_pool_does_not_accept_a_pool_with_a_different_fingerprint(tmp_path):
    write_fingerprint(tmp_path, fingerprint(n_donors=7))
    with pytest.raises(PoolFingerprintError):
        check_pool_fingerprint(tmp_path, fingerprint(), accept_unfingerprinted=True)


# ── through the evaluator ───────────────────────────────────────────────────

def tiny_evaluator(switches=ProtocolSwitches(), dtype=torch.float32, penalty=None):
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    force_stop_at_step(model, STOP_IDS["qwen"][0], 6)
    evaluator = Evaluator(model.to(dtype), TemplateTokenizer("qwen"), device="cpu", switches=switches)
    if penalty is not None:
        original = Evaluator._build_pipeline

        def with_penalty(self, *args, **kwargs):
            pipe, kind = original(self, *args, **kwargs)
            pipe.config.generation_kwargs = dict(pipe.config.generation_kwargs, repetition_penalty=penalty)
            return pipe, kind

        evaluator._build_pipeline = with_penalty.__get__(evaluator)
    return evaluator


def build_sources(evaluator, tmp_path, n_samples=2, pool_size=4, dataset_name="hotpotqa", accept=False, **extra):
    return evaluator._build_donor_sources(
        [CONFIG], DATA[:n_samples], DATA, n_samples, None, "legacy", dataset_name, True, 0, tmp_path / "out",
        str(tmp_path / "pools"), pool_size, accept_unfingerprinted_pool=accept, **extra)


def pool_dir(tmp_path):
    return tmp_path / "pools" / "A_nopass" / "length_matched"


def snapshot(directory):
    return sorted((str(path.relative_to(directory)), path.stat().st_size) for path in Path(directory).rglob("*")
                  if path.is_file())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a_new_pool_gets_a_fingerprint_and_the_same_setup_reuses_it(tmp_path, dtype, capsys):
    build_sources(tiny_evaluator(dtype=dtype), tmp_path)
    assert read_fingerprint(pool_dir(tmp_path))["n_donors"] == 4
    capsys.readouterr()
    before = snapshot(pool_dir(tmp_path))
    build_sources(tiny_evaluator(dtype=dtype), tmp_path)
    assert "Re-using complete length_matched pool" in capsys.readouterr().out
    assert snapshot(pool_dir(tmp_path)) == before


@pytest.mark.parametrize("reason, evaluator_kwargs, call_kwargs", [
    ("switch fix_d3", {"switches": ProtocolSwitches(fix_d3=True)}, {}),
    ("switch fix_d4", {"switches": ProtocolSwitches(fix_d4=True)}, {}),
    ("penalty", {"penalty": 1.0}, {}),
    ("dtype", {"dtype": torch.bfloat16}, {}),
    ("held-out slice", {}, {"n_samples": 3}),
    ("dataset", {}, {"dataset_name": "2wikimultihopqa"}),
])
def test_a_pool_built_for_another_setup_is_refused_and_left_untouched(tmp_path, reason, evaluator_kwargs, call_kwargs):
    build_sources(tiny_evaluator(), tmp_path)
    before = snapshot(pool_dir(tmp_path))
    with pytest.raises(PoolFingerprintError):
        build_sources(tiny_evaluator(**evaluator_kwargs), tmp_path, **call_kwargs)
    assert snapshot(pool_dir(tmp_path)) == before


def test_d2_d11_and_d9_pilots_can_reuse_the_pool_of_an_earlier_pilot(tmp_path, capsys):
    build_sources(tiny_evaluator(), tmp_path)
    capsys.readouterr()
    switches = ProtocolSwitches(fix_d2=True, fix_d11=True, report_d9=True)
    build_sources(tiny_evaluator(switches=switches), tmp_path)
    assert "Re-using complete length_matched pool" in capsys.readouterr().out


def test_a_pool_without_a_fingerprint_is_refused_unless_accepted(tmp_path, capsys):
    build_sources(tiny_evaluator(), tmp_path)
    (pool_dir(tmp_path) / FINGERPRINT_NAME).unlink()
    before = snapshot(pool_dir(tmp_path))
    with pytest.raises(PoolFingerprintError, match="no fingerprint.json"):
        build_sources(tiny_evaluator(), tmp_path)
    assert snapshot(pool_dir(tmp_path)) == before
    capsys.readouterr()
    build_sources(tiny_evaluator(), tmp_path, accept=True)
    out = capsys.readouterr().out
    assert "Re-using complete length_matched pool" in out and "no fingerprint" in out
    assert snapshot(pool_dir(tmp_path)) == before


def test_a_pool_of_another_size_with_the_same_setup_is_rebuilt_as_before(tmp_path):
    build_sources(tiny_evaluator(), tmp_path, pool_size=4)
    build_sources(tiny_evaluator(), tmp_path, pool_size=5)
    index = json.loads((pool_dir(tmp_path) / "index.json").read_text(encoding="utf-8"))
    assert len(index["index"]["1"]) == 5 and read_fingerprint(pool_dir(tmp_path))["n_donors"] == 5


def test_an_incomplete_pool_of_another_setup_is_not_deleted(tmp_path):
    build_sources(tiny_evaluator(), tmp_path)
    index_path = pool_dir(tmp_path) / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["complete"] = False
    index_path.write_text(json.dumps(index), encoding="utf-8")
    before = snapshot(pool_dir(tmp_path))
    with pytest.raises(PoolFingerprintError, match="would be deleted and rebuilt"):
        build_sources(tiny_evaluator(switches=ProtocolSwitches(fix_d3=True)), tmp_path)
    assert snapshot(pool_dir(tmp_path)) == before


def test_an_incomplete_unfingerprinted_pool_is_rebuilt_as_before_and_gets_a_fingerprint(tmp_path):
    build_sources(tiny_evaluator(), tmp_path)
    (pool_dir(tmp_path) / FINGERPRINT_NAME).unlink()
    index_path = pool_dir(tmp_path) / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["complete"] = False
    index_path.write_text(json.dumps(index), encoding="utf-8")
    build_sources(tiny_evaluator(), tmp_path)
    assert read_fingerprint(pool_dir(tmp_path)) is not None
    assert json.loads(index_path.read_text(encoding="utf-8"))["complete"] is True
