"""harness/compare_runs.py and scripts/compare_runs.py: old run vs new run, arm by arm, paired by question index."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.compare_runs import (  # noqa: E402
    FINAL_FILE,
    PARTIAL_FILE,
    compare_arm,
    compare_runs,
    format_percent,
    format_report,
    load_results,
    mean_or_none,
)
from harness.relay_scripts import CELL_ARMS  # noqa: E402


def sample(idx, correct, f1=None, skipped=False):
    record = {"idx": idx, "correct": correct, "f1": f1}
    if skipped:
        record.update({"skipped": True, "correct": None})
    return record


def cell(*samples):
    return {"summary": {"status": "completed"}, "per_sample": list(samples)}


def write_run(directory, results, name=FINAL_FILE):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps(results), encoding="utf-8")
    return directory


def load_script():
    spec = importlib.util.spec_from_file_location("compare_runs_script", ROOT / "scripts" / "compare_runs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── loading ─────────────────────────────────────────────────────────────────

def test_load_results_reads_the_final_file_and_drops_reserved_keys(tmp_path):
    write_run(tmp_path, {"_run_metadata": {"x": 1}, "A_nopass": cell(sample(0, True))})
    assert list(load_results(tmp_path)) == ["A_nopass"]


def test_load_results_refuses_a_run_that_only_has_the_partial_file(tmp_path):
    write_run(tmp_path, {"A_nopass": cell(sample(0, True))}, name=PARTIAL_FILE)
    with pytest.raises(FileNotFoundError, match="has not finished"):
        load_results(tmp_path)


def test_load_results_reads_the_partial_file_only_when_asked(tmp_path):
    write_run(tmp_path, {"A_nopass": cell(sample(0, True))}, name=PARTIAL_FILE)
    assert "A_nopass" in load_results(tmp_path, allow_partial=True)


def test_load_results_prefers_the_final_file_over_the_partial_one(tmp_path):
    write_run(tmp_path, {"A_nopass": cell(sample(0, True))}, name=PARTIAL_FILE)
    write_run(tmp_path, {"A_nopass": cell(sample(0, False))})
    assert load_results(tmp_path, allow_partial=True)["A_nopass"]["per_sample"][0]["correct"] is False


def test_load_results_on_an_empty_directory_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match="neither"):
        load_results(tmp_path)


# ── one arm ─────────────────────────────────────────────────────────────────

def test_mean_or_none():
    assert mean_or_none([]) is None
    assert mean_or_none([0.5, 1.0]) == 0.75


def test_compare_arm_counts_discordant_pairs_and_accuracy_on_the_paired_questions():
    old = cell(sample(0, True, 1.0), sample(1, True, 1.0), sample(2, False, 0.0), sample(3, False, 0.0))
    new = cell(sample(0, True, 1.0), sample(1, False, 0.0), sample(2, True, 1.0), sample(3, True, 0.5))
    entry = compare_arm(old, new)
    assert entry["n_paired"] == 4
    assert (entry["both_correct"], entry["both_wrong"]) == (1, 0)
    assert (entry["old_only_correct"], entry["new_only_correct"], entry["n_discordant"]) == (1, 2, 3)
    assert entry["accuracy_old"] == 0.5 and entry["accuracy_new"] == 0.75
    assert entry["mean_f1_old"] == 0.5 and entry["mean_f1_new"] == 0.625


def test_compare_arm_p_value_is_the_exact_binomial_test():
    old = cell(*[sample(i, True) for i in range(10)])
    new = cell(*[sample(i, False) for i in range(10)])
    entry = compare_arm(old, new)
    assert entry["old_only_correct"] == 10 and entry["new_only_correct"] == 0
    assert entry["mcnemar_exact_p"] == pytest.approx(2 * 0.5 ** 10)


def test_compare_arm_pairs_by_question_index_not_by_position():
    old = cell(sample(5, True), sample(6, False), sample(7, True))
    new = cell(sample(7, True), sample(5, False))
    entry = compare_arm(old, new)
    assert entry["n_paired"] == 2
    assert (entry["old_only_correct"], entry["new_only_correct"], entry["both_correct"]) == (1, 0, 1)


def test_compare_arm_leaves_out_questions_skipped_in_either_run():
    old = cell(sample(0, True), sample(1, True), sample(2, None, skipped=True))
    new = cell(sample(0, True), sample(1, None, skipped=True), sample(2, True))
    entry = compare_arm(old, new)
    assert entry["n_paired"] == 1
    assert (entry["n_old"], entry["n_new"]) == (3, 3)


def test_compare_arm_with_no_common_question_reports_an_error_instead_of_raising():
    entry = compare_arm(cell(sample(0, True)), cell(sample(1, True)))
    assert entry["n_paired"] == 0 and "error" in entry


def test_compare_arm_with_a_missing_cell_names_the_run_that_lacks_it():
    assert compare_arm(None, cell(sample(0, True))) == {"missing_in": ["old"]}
    assert compare_arm(cell(sample(0, True)), None) == {"missing_in": ["new"]}
    assert compare_arm(None, None) == {"missing_in": ["old", "new"]}


def test_compare_arm_f1_ignores_questions_without_an_f1():
    entry = compare_arm(cell(sample(0, True, None), sample(1, True, 1.0)),
                        cell(sample(0, True, 0.5), sample(1, True, 1.0)))
    assert entry["mean_f1_old"] == 1.0
    assert entry["mean_f1_new"] == 0.75


# ── whole runs ──────────────────────────────────────────────────────────────

def two_runs():
    old = {CELL_ARMS["real"]: cell(sample(0, True), sample(1, False)),
           CELL_ARMS["none"]: cell(sample(0, False), sample(1, False))}
    new = {CELL_ARMS["real"]: cell(sample(0, True), sample(1, True)),
           CELL_ARMS["none"]: cell(sample(0, False), sample(1, False))}
    return old, new


def test_compare_runs_maps_arm_names_to_config_names():
    old, new = two_runs()
    report = compare_runs(old, new, ["real", "none", "wrong"])
    assert report["real"]["config"] == "A_nopass" and report["real"]["new_only_correct"] == 1
    assert report["none"]["config"] == "A_nopass_audit_dropped" and report["none"]["n_discordant"] == 0
    assert report["wrong"] == {"missing_in": ["old", "new"], "config": "A_nopass_audit_length_matched"}


def test_compare_runs_only_reports_the_arms_asked_for():
    old, new = two_runs()
    assert list(compare_runs(old, new, ["none"])) == ["none"]


def test_format_percent():
    assert format_percent(None) == "-"
    assert format_percent(0.5).strip() == "50.0%"


def test_format_report_has_one_line_per_arm_and_says_what_is_missing():
    old, new = two_runs()
    text = format_report(compare_runs(old, new, ["real", "none", "wrong"]), "OLD", "NEW")
    assert "old = OLD" in text and "new = NEW" in text
    lines = text.splitlines()
    assert any(line.startswith("real") and "50.0%" in line and "100.0%" in line for line in lines)
    assert any(line.startswith("wrong") and "missing in the old and new run" in line for line in lines)
    assert "McNemar p" in text


def test_format_report_shows_the_no_overlap_error():
    report = compare_runs({CELL_ARMS["real"]: cell(sample(0, True))}, {CELL_ARMS["real"]: cell(sample(9, True))},
                          ["real"])
    assert "no question was scored in both runs" in format_report(report, "o", "n")


# ── the command-line script ─────────────────────────────────────────────────

def test_script_prints_the_table_and_writes_the_json_when_asked(tmp_path, capsys):
    old, new = two_runs()
    old_dir = write_run(tmp_path / "old", old)
    new_dir = write_run(tmp_path / "new", new)
    output = tmp_path / "out.json"
    load_script().main([str(old_dir), str(new_dir), "--arms", "real", "none", "--output", str(output)])
    printed = capsys.readouterr().out
    arm_lines = [line.split()[0] for line in printed.splitlines() if line.split()[:1] in (["real"], ["none"], ["wrong"])]
    assert arm_lines == ["real", "none"]
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["arms"]["real"]["new_only_correct"] == 1
    assert set(saved["arms"]) == {"real", "none"}


def test_script_leaves_both_run_directories_untouched(tmp_path):
    old, new = two_runs()
    old_dir = write_run(tmp_path / "old", old)
    new_dir = write_run(tmp_path / "new", new)
    before = {path: path.read_bytes() for directory in (old_dir, new_dir) for path in directory.iterdir()}
    load_script().main([str(old_dir), str(new_dir)])
    after = {path: path.read_bytes() for directory in (old_dir, new_dir) for path in directory.iterdir()}
    assert before == after


def test_script_refuses_an_unfinished_run(tmp_path):
    old, new = two_runs()
    old_dir = write_run(tmp_path / "old", old)
    live_dir = write_run(tmp_path / "live", new, name=PARTIAL_FILE)
    with pytest.raises(FileNotFoundError):
        load_script().main([str(old_dir), str(live_dir)])


def test_script_arms_default_to_all_three():
    args = load_script().parse_args(["a", "b"])
    assert args.arms == ["real", "none", "wrong"]
    assert args.allow_partial is False and args.output is None


def test_script_reads_a_real_saved_run_file():
    """The saved n=300 run has all three arms; comparing it with itself must give zero discordant questions."""
    saved = ROOT / "results" / "v13_n300"
    if not (saved / FINAL_FILE).exists():
        pytest.skip("results/v13_n300 is not in this checkout")
    results = load_results(saved)
    report = compare_runs(results, results, ["real", "none", "wrong"])
    for arm, entry in report.items():
        assert entry["n_discordant"] == 0, arm
        assert entry["mcnemar_exact_p"] == 1.0, arm
        assert entry["accuracy_old"] == entry["accuracy_new"], arm
    assert report["real"]["n_paired"] > 100
