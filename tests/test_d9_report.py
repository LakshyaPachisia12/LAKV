"""D9 reporting (docs/PROTOCOL_V2.md, --report_d9): lakv/d9_report.py and its evaluator wiring. Output only.

The pipeline is replaced by a small fake whose answers are scripted per question, so the counts can be worked by hand.
Tiny-model runs with real pipelines are covered by the other switch tests; D9 changes no generation, so there is no
fp32/bf16 behaviour of its own to test.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lakv.causal_audit import NoMatchedDonor  # noqa: E402
from lakv.d9_report import (  # noqa: E402
    cell_report,
    d9_report,
    format_cell,
    length_ratio_check,
    matched_indices,
    paired_summary,
    restrict_to,
    wrong_arm_configs,
)
from lakv.evaluator import Evaluator  # noqa: E402
from lakv.protocol import ProtocolSwitches  # noqa: E402

WRONG = "A_nopass_audit_length_matched"
REAL = "A_nopass"
NONE = "A_nopass_audit_dropped"


def sample(idx, correct, ratio=None, skipped=False, oom=False):
    record = {"idx": idx, "question": f"q{idx}", "correct": correct, "f1": 0.0, "audit_logs": []}
    if ratio is not None:
        record["audit_logs"] = [{"agent_idx": 1, "len_ratio": ratio}]
    if skipped:
        record.update({"skipped": True, "skip_reason": "no donor within 5% of target length", "correct": None})
    if oom:
        record.update({"oom_skipped": True})
    return record


def results():
    """Real 3/5, none 1/5 correct; the wrong arm skips question 3 and scores the other four."""
    return {
        REAL: {"per_sample": [sample(0, True), sample(1, True), sample(2, True), sample(3, False), sample(4, False)]},
        NONE: {"per_sample": [sample(0, False), sample(1, False), sample(2, True), sample(3, False), sample(4, False)]},
        WRONG: {"per_sample": [sample(0, False, 0.97), sample(1, True, 1.02), sample(2, False, 1.05),
                               sample(3, None, skipped=True), sample(4, False, 0.96)]},
    }


# ── pieces ──────────────────────────────────────────────────────────────────

def test_wrong_arm_configs_finds_only_the_length_matched_cells():
    assert wrong_arm_configs(results()) == [WRONG]
    assert wrong_arm_configs({REAL: {"per_sample": []}}) == []


def test_matched_indices_leave_out_donor_skips_and_out_of_memory_skips():
    samples = [sample(0, True), sample(1, None, skipped=True), sample(2, False, oom=True), sample(3, True)]
    assert matched_indices(samples) == [0, 3]


def test_length_ratio_check_counts_hops_outside_the_tolerance():
    check = length_ratio_check(results()[WRONG]["per_sample"])
    assert check["n_hops"] == 4 and check["n_outside_tolerance"] == 0
    assert (check["min_ratio"], check["max_ratio"]) == (0.96, 1.05)
    outside = length_ratio_check([sample(0, True, 1.2), sample(1, True, 0.99)])
    assert outside["n_outside_tolerance"] == 1


def test_length_ratio_check_without_any_logged_ratio():
    check = length_ratio_check([sample(0, True)])
    assert check["n_hops"] == 0 and check["min_ratio"] is None


def test_restrict_to_keeps_only_the_listed_questions():
    samples = [sample(i, True) for i in range(4)]
    assert [s["idx"] for s in restrict_to(samples, [1, 3])] == [1, 3]
    assert len(restrict_to(samples, None)) == 4


def test_paired_summary_counts_by_hand():
    summary = paired_summary(results()[REAL]["per_sample"], results()[NONE]["per_sample"])
    assert summary["n_paired"] == 5
    assert (summary["a_only_correct"], summary["b_only_correct"]) == (2, 0)
    assert summary["accuracy_a"] == pytest.approx(0.6) and summary["accuracy_b"] == pytest.approx(0.2)
    assert summary["mcnemar_exact_p"] == pytest.approx(0.5)


def test_paired_summary_with_no_common_question_is_none():
    assert paired_summary([sample(0, True)], [sample(1, True)]) is None


# ── the cell report ─────────────────────────────────────────────────────────

def test_cell_report_lists_the_skip_and_reports_real_vs_none_on_both_sets():
    report = cell_report(results(), WRONG, n_expected=5)
    assert (report["n_expected"], report["n_matched"], report["n_skipped"]) == (5, 4, 1)
    assert report["matched_idx"] == [0, 1, 2, 4]
    assert report["skipped"] == [{"idx": 3, "question": "q3", "kind": "donor_unavailable",
                                  "reason": "no donor within 5% of target length"}]
    full = report["real_vs_none"]["full_set"]
    matched = report["real_vs_none"]["matched_subset"]
    assert full["n_paired"] == 5 and matched["n_paired"] == 4
    assert (full["a_only_correct"], matched["a_only_correct"]) == (2, 2)
    assert report["real_vs_wrong_matched_subset"]["n_paired"] == 4


def test_cell_report_says_which_arm_is_missing():
    partial = {WRONG: results()[WRONG], REAL: results()[REAL]}
    report = cell_report(partial, WRONG, n_expected=5)
    assert report["real_vs_none"] == {"missing": [NONE]}


def test_d9_report_has_one_cell_per_wrong_arm_and_none_without():
    assert list(d9_report(results(), 5)["cells"]) == [WRONG]
    assert d9_report({REAL: results()[REAL]}, 5) == {"cells": {}}


def test_format_cell_prints_the_skip_count_and_both_comparisons():
    text = format_cell(cell_report(results(), WRONG, 5))
    assert "4/5 questions matched, 1 skipped" in text
    assert "real vs none, full_set: n=5" in text and "real vs none, matched_subset: n=4" in text
    assert "McNemar p=0.5000" in text


def test_format_cell_for_a_cell_without_its_none_arm():
    text = format_cell(cell_report({WRONG: results()[WRONG], REAL: results()[REAL]}, WRONG, 5))
    assert "not reported, missing" in text


# ── the evaluator ───────────────────────────────────────────────────────────

DATA = [{"question": f"Context: c\n\nQuestion: q{i}", "answer": "gold"} for i in range(4)]


class ScriptedPipe:
    """Real arm right on questions 0 and 1; the others wrong. Raises NoMatchedDonor on q3 when asked."""

    def __init__(self, right_on, no_donor_on=()):
        self.config = SimpleNamespace(print_raw_outputs=False)
        self.last_run_offset_logs = []
        self.last_run_audit_logs = []
        self.last_run_d3_log = []
        self.right_on, self.no_donor_on = right_on, no_donor_on

    def run(self, question, **kwargs):
        if any(marker in question for marker in self.no_donor_on):
            raise NoMatchedDonor("no donor within 5% of target length", {"mode": "length_matched"})
        answer = "gold" if any(marker in question for marker in self.right_on) else "nope"
        return SimpleNamespace(answer=f"The answer is: {answer}", hop_stats=[], hop_texts=["r"],
                               total_compressed_mb=1.0, total_original_mb=2.0, overall_compression_ratio=2.0,
                               finalizer_latency_seconds=0.1)


def run_cell(monkeypatch, tmp_path, switches):
    pipes = {REAL: ScriptedPipe(["q0", "q1", "q2"]), NONE: ScriptedPipe(["q0"]),
             WRONG: ScriptedPipe(["q1"], no_donor_on=["q3"])}
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.model = SimpleNamespace(config=SimpleNamespace(_name_or_path="fake", num_hidden_layers=2), dtype="fp32")
    evaluator.tokenizer, evaluator.device = None, "cpu"
    evaluator.switches = switches
    monkeypatch.setattr(Evaluator, "_build_pipeline", lambda self, name, *a, **k: (pipes[name], "multi"))
    monkeypatch.setattr(Evaluator, "_build_donor_sources", lambda self, *a, **k: {})
    evaluator.run_experiment(DATA, None, configs_to_run=[REAL, NONE, WRONG], n_samples=4, output_dir=str(tmp_path),
                             dataset_name="hotpotqa")


def test_with_the_switch_the_run_writes_d9_report_json_and_prints_the_cell(monkeypatch, tmp_path, capsys):
    run_cell(monkeypatch, tmp_path, ProtocolSwitches(report_d9=True))
    report = json.loads((tmp_path / "d9_report.json").read_text(encoding="utf-8"))
    cell = report["cells"][WRONG]
    assert cell["n_expected"] == 4 and cell["n_skipped"] == 1 and cell["skipped"][0]["idx"] == 3
    assert cell["real_vs_none"]["full_set"]["n_paired"] == 4
    assert cell["real_vs_none"]["matched_subset"]["n_paired"] == 3
    assert "[D9] A_nopass_audit_length_matched: 3/4 questions matched, 1 skipped" in capsys.readouterr().out


def test_without_the_switch_no_d9_file_is_written_and_nothing_is_printed(monkeypatch, tmp_path, capsys):
    run_cell(monkeypatch, tmp_path, ProtocolSwitches())
    assert not (tmp_path / "d9_report.json").exists()
    assert "[D9]" not in capsys.readouterr().out
    assert (tmp_path / "skipped_questions.json").exists()
