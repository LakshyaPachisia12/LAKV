"""Golden-file test: with every protocol switch off, the pipeline is byte-identical to the pre-switch pipeline.

tests/golden/pipeline_v1.json was captured from the pipeline before any switch existed
(scripts/make_golden_pipeline_v1.py, which refuses to overwrite it). Tiny random model, fp32, CPU.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import TemplateTokenizer, build_probe_context, fake_question  # noqa: E402
from harness.arm_parity import ARM_CONFIGS  # noqa: E402
from harness.golden import (  # noqa: E402
    SnapshotRecorder,
    build_padded_pool,
    cache_length,
    rounded_checksum,
    snapshot_arm,
    strip_times,
)

GOLDEN = ROOT / "tests" / "golden" / "pipeline_v1.json"


def load_maker():
    spec = importlib.util.spec_from_file_location("make_golden_pipeline_v1",
                                                  ROOT / "scripts" / "make_golden_pipeline_v1.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def first_difference(expected, actual, path="root"):
    """Path of the first place two JSON-like values differ, or None."""
    if type(expected) is not type(actual):
        return f"{path}: type {type(expected).__name__} vs {type(actual).__name__}"
    if isinstance(expected, dict):
        for key in sorted(set(expected) | set(actual)):
            if key not in expected or key not in actual:
                return f"{path}.{key}: present in only one"
            found = first_difference(expected[key], actual[key], f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(expected, list):
        if len(expected) != len(actual):
            return f"{path}: length {len(expected)} vs {len(actual)}"
        for position, (a, b) in enumerate(zip(expected, actual)):
            found = first_difference(a, b, f"{path}[{position}]")
            if found:
                return found
        return None
    return None if expected == actual else f"{path}: {expected!r} vs {actual!r}"


def test_pipeline_with_every_switch_off_reproduces_the_golden_file():
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    current = json.loads(json.dumps(load_maker().build_golden()))
    assert first_difference(golden, current) is None


def test_golden_file_covers_both_styles_all_arms_and_the_evaluator_records():
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert set(golden) == {"qwen", "mistral"}
    for style in golden:
        assert set(golden[style]["arms"]) == {"real", "none", "zeroed", "random", "padded"}
        assert set(golden[style]["evaluator_records"]) == {"A_nopass", "A_nopass_audit_dropped"}
        assert all(len(runs) == 2 for runs in golden[style]["arms"].values())


def test_first_difference_helper():
    assert first_difference({"a": [1, 2]}, {"a": [1, 2]}) is None
    assert first_difference({"a": [1, 2]}, {"a": [1, 3]}) == "root.a[1]: 2 vs 3"
    assert "length" in first_difference([1], [1, 2])
    assert "present in only one" in first_difference({"a": 1}, {"b": 1})


def test_rounded_checksum_and_cache_length():
    kv = ((torch.full((1, 2, 3, 4), 1.0), torch.full((1, 2, 3, 4), -2.0)),)
    assert rounded_checksum(kv) == 72.0          # 24 values of |1| plus 24 values of |-2|
    assert cache_length(kv) == 3 and cache_length(None) == 0


def test_strip_times_removes_only_timing_keys():
    value = {"idx": 1, "latency_s": 2.0, "hop_stats": [{"latency_seconds": 1.0, "n": 3}], "finalizer_latency_s": 1}
    assert strip_times(value) == {"idx": 1, "hop_stats": [{"n": 3}]}


def test_snapshot_arm_and_recorder_on_a_tiny_model():
    model, tokenizer, _special = build_probe_context("qwen")
    records = snapshot_arm(model, tokenizer, ARM_CONFIGS["real"], [fake_question(0)])
    assert len(records) == 1
    hops = records[0]["hops"]
    assert [h["kind"] for h in hops] == ["intermediate", "intermediate", "final"]
    assert hops[1]["injected_len"] == hops[0]["out_len"] > 0
    assert hops[0]["injected_len"] == 0 and hops[0]["injected_checksum"] is None


def test_recorder_uninstall_restores_the_methods():
    from harness.arm_parity import build_probe_pipeline

    model, tokenizer, _special = build_probe_context("qwen")
    pipe = build_probe_pipeline(model, tokenizer, ARM_CONFIGS["real"])
    before = (pipe._generate, pipe._generate_intermediate_with_hidden)
    recorder = SnapshotRecorder(pipe)
    recorder.install()
    assert pipe._generate != before[0]
    recorder.uninstall()
    assert (pipe._generate, pipe._generate_intermediate_with_hidden) == before


def test_build_padded_pool_holds_every_donor_for_each_receiver_hop():
    model, tokenizer, _special = build_probe_context("mistral")
    pool = build_padded_pool(model, tokenizer, [fake_question(2), fake_question(3)])
    assert pool.size(1) == 2 and pool.size(2) == 2


def test_the_golden_file_is_never_overwritten():
    with pytest.raises(SystemExit):
        load_maker().main()
