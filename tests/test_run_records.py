"""What a run writes down about the protocol switches: the printed list, the cell summary, resume.

The pipeline is replaced by a small fake, so these tests check the evaluator's bookkeeping, not model behaviour.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lakv.evaluator import Evaluator  # noqa: E402
from lakv.protocol import ProtocolSwitches, describe_switches  # noqa: E402

DATA = [{"question": f"Context: c\n\nQuestion: q{i}", "answer": f"gold{i}"} for i in range(3)]


class FakePipe:
    """Answers every question."""

    def __init__(self):
        self.config = SimpleNamespace(print_raw_outputs=False)
        self.last_run_offset_logs = []
        self.last_run_audit_logs = []
        self.last_run_d3_log = []

    def run(self, question, **kwargs):
        return SimpleNamespace(answer="The answer is: gold0", hop_stats=[], hop_texts=["r"], total_compressed_mb=1.0,
                               total_original_mb=2.0, overall_compression_ratio=2.0, finalizer_latency_seconds=0.1)


def make_evaluator(monkeypatch, switches=None):
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.model = SimpleNamespace(config=SimpleNamespace(_name_or_path="fake", num_hidden_layers=2), dtype="fp32")
    evaluator.tokenizer, evaluator.device = None, "cpu"
    if switches is not None:
        evaluator.switches = switches
    monkeypatch.setattr(Evaluator, "_build_pipeline", lambda self, *a, **k: (FakePipe(), "multi"))
    monkeypatch.setattr(Evaluator, "_build_donor_sources", lambda self, *a, **k: {})
    return evaluator


def run(evaluator, tmp_path, configs=("A_nopass",), **kwargs):
    return evaluator.run_experiment(DATA, None, configs_to_run=list(configs), n_samples=3, output_dir=str(tmp_path),
                                    dataset_name="hotpotqa", **kwargs)


# ── the switch list ─────────────────────────────────────────────────────────

def test_describe_switches_names_the_ones_that_are_on():
    assert describe_switches(ProtocolSwitches()) == "protocol switches: none on (v1 behaviour)"
    line = describe_switches(ProtocolSwitches(fix_d3=True, fix_d4=True))
    assert line == "protocol switches on: fix_d3, fix_d4"


def test_a_run_prints_the_switch_list_first(monkeypatch, tmp_path, capsys):
    run(make_evaluator(monkeypatch, ProtocolSwitches(fix_d1_hop0=True)), tmp_path)
    assert "[Evaluator] protocol switches on: fix_d1_hop0" in capsys.readouterr().out


def test_the_cell_summary_records_the_active_switches(monkeypatch, tmp_path):
    switches = ProtocolSwitches(fix_d3=True, fix_d4=True)
    result = run(make_evaluator(monkeypatch, switches), tmp_path)
    assert result["A_nopass"]["summary"]["protocol_switches_on"] == ["fix_d3", "fix_d4"]
    saved = json.loads((tmp_path / "experiment_results.json").read_text(encoding="utf-8"))
    assert saved["A_nopass"]["summary"]["protocol_switches_on"] == ["fix_d3", "fix_d4"]


def test_with_every_switch_off_the_summary_records_an_empty_list(monkeypatch, tmp_path):
    result = run(make_evaluator(monkeypatch), tmp_path)
    assert result["A_nopass"]["summary"]["protocol_switches_on"] == []


def test_resuming_with_other_switches_is_refused(monkeypatch, tmp_path):
    run(make_evaluator(monkeypatch, ProtocolSwitches(fix_d3=True)), tmp_path)
    other = make_evaluator(monkeypatch, ProtocolSwitches(fix_d4=True))
    with pytest.raises(ValueError, match="cannot resume"):
        run(other, tmp_path, resume=True)


def test_resuming_with_the_same_switches_is_allowed(monkeypatch, tmp_path):
    run(make_evaluator(monkeypatch, ProtocolSwitches(fix_d3=True)), tmp_path)
    again = run(make_evaluator(monkeypatch, ProtocolSwitches(fix_d3=True)), tmp_path, resume=True)
    assert again["A_nopass"]["summary"]["status"] == "completed"


def test_a_cell_saved_before_switches_were_recorded_counts_as_none_on():
    evaluator = Evaluator.__new__(Evaluator)
    old_cell = {"A": {"summary": {"status": "completed"}}}
    evaluator._check_resume_switches(old_cell)
    evaluator.switches = ProtocolSwitches(fix_d3=True)
    with pytest.raises(ValueError):
        evaluator._check_resume_switches(old_cell)


# ── run.py hands the switches to the sanity mode ────────────────────────────

def test_sanity_mode_hands_the_switches_to_the_evaluator(monkeypatch, tmp_path):
    import argparse

    import lakv.evaluator as evaluator_module
    import lakv.kv_compressor as compressor_module
    import run as run_module
    from lakv.protocol import add_protocol_arguments

    seen = {}

    class RecordingEvaluator:
        def __init__(self, model, tokenizer, device="cuda", switches=None):
            seen["switches"] = switches

        def run_sanity_check(self, **kwargs):
            seen["sanity_called"] = True

    monkeypatch.setattr(evaluator_module, "Evaluator", RecordingEvaluator)
    monkeypatch.setattr(compressor_module.KVCompressor, "run_sanity_check", staticmethod(lambda device: None))
    monkeypatch.setattr(run_module, "load_model", lambda name, device: (None, None))
    monkeypatch.setattr(run_module, "load_dataset_samples", lambda *a, **k: [])
    monkeypatch.setattr(run_module, "_write_run_metadata", lambda *a, **k: None)
    parser = argparse.ArgumentParser()
    add_protocol_arguments(parser)
    args = parser.parse_args(["--protocol", "v2"])
    args.__dict__.update(profile_path="p.json", device="cpu", output_dir=str(tmp_path), model="m", dataset="hotpotqa",
                         arch="legacy", print_raw_outputs=False, greedy=True)
    run_module.mode_sanity(args)
    assert seen["sanity_called"] is True
    assert seen["switches"].enabled() == ["fix_d3", "fix_d1_hop0", "fix_d1_receivers", "fix_d4", "fix_d2", "fix_d11", "report_d9"]
