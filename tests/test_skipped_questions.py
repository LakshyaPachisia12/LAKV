"""skipped_questions.json: every question an arm skipped, with the reason (lakv/skipped.py and the evaluator)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lakv.causal_audit import NoMatchedDonor  # noqa: E402
from lakv.evaluator import Evaluator  # noqa: E402
from lakv.skipped import skip_entry, skipped_questions_report  # noqa: E402

DATA = [{"question": f"Context: c\n\nQuestion: q{i}", "answer": f"gold{i}"} for i in range(3)]


class FakePipe:
    """Answers every question; raises NoMatchedDonor on the questions in `no_donor`."""

    def __init__(self, no_donor=()):
        self.config = SimpleNamespace(print_raw_outputs=False)
        self.last_run_offset_logs = []
        self.last_run_audit_logs = []
        self.last_run_d3_log = []
        self.no_donor = set(no_donor)

    def run(self, question, **kwargs):
        for marker in self.no_donor:
            if marker in question:
                raise NoMatchedDonor("no donor within 5% of target length", {"mode": "length_matched"})
        return SimpleNamespace(answer="The answer is: gold0", hop_stats=[], hop_texts=["r"], total_compressed_mb=1.0,
                               total_original_mb=2.0, overall_compression_ratio=2.0, finalizer_latency_seconds=0.1)


def make_evaluator(monkeypatch, no_donor=()):
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.model = SimpleNamespace(config=SimpleNamespace(_name_or_path="fake", num_hidden_layers=2), dtype="fp32")
    evaluator.tokenizer, evaluator.device = None, "cpu"
    monkeypatch.setattr(Evaluator, "_build_pipeline", lambda self, *a, **k: (FakePipe(no_donor), "multi"))
    monkeypatch.setattr(Evaluator, "_build_donor_sources", lambda self, *a, **k: {})
    return evaluator


def run(evaluator, tmp_path, configs=("A_nopass",)):
    return evaluator.run_experiment(DATA, None, configs_to_run=list(configs), n_samples=3, output_dir=str(tmp_path),
                                    dataset_name="hotpotqa")


def test_skip_entry_for_a_scored_donor_skipped_and_oom_sample():
    assert skip_entry({"idx": 0, "question": "q", "correct": True}) is None
    donor = skip_entry({"idx": 1, "question": "q1", "skipped": True, "skip_reason": "no donor within 5%"})
    assert donor == {"idx": 1, "question": "q1", "kind": "donor_unavailable", "reason": "no donor within 5%"}
    oom = skip_entry({"idx": 2, "question": "q2", "oom_skipped": True})
    assert oom == {"idx": 2, "question": "q2", "kind": "out_of_memory", "reason": "out of memory"}


def test_report_lists_every_config_even_with_nothing_skipped():
    results = {"A": {"per_sample": [{"idx": 0, "correct": True}]},
               "B": {"per_sample": [{"idx": 0, "skipped": True, "skip_reason": "r", "question": "q"}]},
               "_run_metadata": {"x": 1}}
    report = skipped_questions_report(results, n_expected=1)
    assert report["n_expected"] == 1
    assert set(report["configs"]) == {"A", "B"}
    assert report["configs"]["A"] == {"n_skipped": 0, "skipped": []}
    assert report["configs"]["B"]["n_skipped"] == 1
    assert report["configs"]["B"]["skipped"][0]["reason"] == "r"


def test_the_run_writes_skipped_questions_json_with_the_reason(monkeypatch, tmp_path):
    evaluator = make_evaluator(monkeypatch, no_donor=["q1"])
    run(evaluator, tmp_path, configs=["A_audit_length_matched", "A_nopass"])
    report = json.loads((tmp_path / "skipped_questions.json").read_text(encoding="utf-8"))
    assert report["n_expected"] == 3
    cell = report["configs"]["A_audit_length_matched"]
    assert cell["n_skipped"] == 1
    assert cell["skipped"][0]["idx"] == 1
    assert cell["skipped"][0]["reason"] == "no donor within 5% of target length"
    assert cell["skipped"][0]["kind"] == "donor_unavailable"
    assert "q1" in cell["skipped"][0]["question"]


def test_skipped_questions_json_is_a_new_file_and_the_other_outputs_are_still_written(monkeypatch, tmp_path):
    run(make_evaluator(monkeypatch), tmp_path)
    names = {path.name for path in tmp_path.iterdir()}
    assert {"experiment_results.json", "experiment_results.partial.json", "results_table.csv",
            "per_hop_stats.json", "skipped_questions.json"} <= names


def test_a_run_with_no_skips_still_writes_the_file_with_zero_counts(monkeypatch, tmp_path):
    run(make_evaluator(monkeypatch), tmp_path)
    report = json.loads((tmp_path / "skipped_questions.json").read_text(encoding="utf-8"))
    assert report["configs"]["A_nopass"]["n_skipped"] == 0
