"""harness/capped_hops.py and scripts/count_capped_hops.py on a tiny fake run directory. A word is a token here, so every length
is known by construction; the real tokenizer is replaced. Nothing is read from results/ except one optional real-run check."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.capped_hops import (  # noqa: E402
    count_cell,
    count_run,
    format_report,
    has_turn_texts,
    method_text,
    turn_texts,
)

CAP = 512


def words(n):
    return " ".join(["w"] * n)


def count_words(text):
    return len(text.split())


def sample(idx, hop0, hop1, final, d3=None, skipped=False):
    record = {"idx": idx, "hop_texts": [words(hop0), words(hop1)], "raw_answer": words(final), "correct": True}
    if d3 is not None:
        record["d3"] = d3
    if skipped:
        record.update({"skipped": True, "hop_texts": [], "raw_answer": None})
    return record


def fake_results():
    return {
        "_run_metadata": {"model": "fake/model"},
        "A_nopass": {"per_sample": [sample(0, 100, 100, 20), sample(1, 512, 100, 20), sample(2, 100, 512, 512),
                                    sample(3, 508, 100, 20)]},
        "A_nopass_audit_length_matched": {"per_sample": [sample(0, 10, 10, 10), sample(1, 10, 10, 10, skipped=True)]},
    }


def load_script():
    spec = importlib.util.spec_from_file_location("count_capped_under_test", ROOT / "scripts" / "count_capped_hops.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── the counting ────────────────────────────────────────────────────────────

def test_turn_texts_lists_the_hop_texts_then_the_final_answer():
    assert turn_texts({"hop_texts": ["a", "b"], "raw_answer": "c"}) == ["a", "b", "c"]
    assert turn_texts({"raw_answer": "c"}) == ["c"]


def test_has_turn_texts_is_false_for_cells_without_them_and_for_empty_cells():
    assert has_turn_texts({"per_sample": [sample(0, 1, 1, 1)]}) is True
    assert has_turn_texts({"per_sample": [{"idx": 0, "correct": True}]}) is False
    assert has_turn_texts({"per_sample": []}) is False
    assert has_turn_texts({"per_sample": [sample(0, 1, 1, 1), sample(1, 1, 1, 1, skipped=True)]}) is True


def test_count_cell_counts_capped_turns_questions_with_a_capped_turn_and_near_misses():
    counts = count_cell(fake_results()["A_nopass"], count_words, CAP, margin=8)
    assert counts["n_questions"] == 4 and counts["n_turns"] == 12
    assert counts["n_capped"] == 3
    assert counts["n_questions_with_capped"] == 2
    assert counts["n_near_cap"] == 1          # the 508-token turn, below the cap but within 8
    assert counts["longest_turn_tokens"] == 512
    assert counts["capped_by_hop"] == {"hop 0 (Reasoner)": 1, "hop 1 (Verifier)": 1, "hop 2 (Finalizer)": 1}


def test_a_turn_one_token_under_the_cap_is_not_capped_and_one_at_the_cap_is():
    cell = {"per_sample": [sample(0, 511, 1, 1), sample(1, 512, 1, 1)]}
    counts = count_cell(cell, count_words, CAP)
    assert counts["n_capped"] == 1 and counts["n_questions_with_capped"] == 1 and counts["n_near_cap"] == 1


def test_skipped_questions_and_empty_turns_are_left_out():
    cell = {"per_sample": [sample(0, 5, 5, 5), sample(1, 5, 5, 5, skipped=True),
                           {"idx": 2, "hop_texts": ["a"], "raw_answer": None, "oom_skipped": True}]}
    counts = count_cell(cell, count_words, CAP)
    assert counts["n_questions"] == 1 and counts["n_turns"] == 3


def test_exact_flags_of_a_d3_run_are_compared_with_the_inference():
    flags = [{"agent_idx": 0, "capped": True}, {"agent_idx": 1, "capped": False}]
    agreeing = {"per_sample": [sample(0, 512, 100, 20, d3=flags)]}
    counts = count_cell(agreeing, count_words, CAP)
    assert (counts["exact_flags_intermediate"], counts["exact_flags_capped"], counts["exact_flags_agree"]) == (2, 1, 2)
    disagreeing = {"per_sample": [sample(0, 100, 100, 20, d3=flags)]}
    assert count_cell(disagreeing, count_words, CAP)["exact_flags_agree"] == 1


def test_count_run_skips_reserved_keys_filters_configs_and_marks_cells_without_texts():
    results = fake_results()
    results["A_nopass_audit_real_pad10"] = {"per_sample": [{"idx": 0, "correct": True}]}
    report = count_run(results, count_words, CAP)
    assert set(report) == {"A_nopass", "A_nopass_audit_length_matched", "A_nopass_audit_real_pad10"}
    assert "cannot_count" in report["A_nopass_audit_real_pad10"]
    assert set(count_run(results, count_words, CAP, configs=["A_nopass"])) == {"A_nopass"}


def test_the_report_says_how_a_cap_is_known_and_that_it_is_an_inference():
    text = format_report(count_run(fake_results(), count_words, CAP), CAP, 8, "fake/model")
    assert "HOW A CAPPED TURN IS DETECTED" in text and "This is an inference" in text
    assert "not its token count and not a" in text
    assert "No cell here has exact capped flags" in text
    assert "A_nopass: 4 questions, 12 turns; capped turns 3 (25.0%); questions with at least one capped turn 2" in text


def test_the_method_text_mentions_exact_flags_only_when_the_run_has_them():
    assert any("exact capped flag" in line for line in method_text(512, 8, "m", True))
    assert any("No cell here has exact" in line for line in method_text(512, 8, "m", False))


def test_a_cell_that_saved_no_texts_is_reported_as_not_countable():
    results = {"X": {"per_sample": [{"idx": 0, "correct": True}]}}
    assert "CANNOT COUNT" in format_report(count_run(results, count_words, CAP), CAP, 8, "m")


# ── the script ──────────────────────────────────────────────────────────────

def write_run(tmp_path, results=None):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "experiment_results.json").write_text(json.dumps(results or fake_results()), encoding="utf-8")
    return run_dir


def test_the_script_prints_the_counts_and_the_method_and_reads_only(tmp_path, capsys, monkeypatch):
    script = load_script()
    monkeypatch.setattr(script, "load_token_counter", lambda model_name: count_words)
    run_dir = write_run(tmp_path)
    before = (run_dir / "experiment_results.json").read_bytes()
    assert script.main([str(run_dir)]) == 0
    printed = capsys.readouterr().out
    assert "tokenizer: fake/model" in printed and "HOW A CAPPED TURN IS DETECTED" in printed
    assert "capped turns 3" in printed and "A_nopass_audit_length_matched: 1 questions" in printed
    assert (run_dir / "experiment_results.json").read_bytes() == before
    assert [path.name for path in run_dir.iterdir()] == ["experiment_results.json"]


def test_the_script_writes_json_only_where_asked(tmp_path, monkeypatch):
    script = load_script()
    monkeypatch.setattr(script, "load_token_counter", lambda model_name: count_words)
    output = tmp_path / "counts.json"
    script.main([str(write_run(tmp_path)), "--output", str(output), "--configs", "A_nopass"])
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["cap"] == 512 and list(saved["counts"]) == ["A_nopass"] and saved["counts"]["A_nopass"]["n_capped"] == 3


def test_the_script_says_plainly_when_the_tokenizer_is_missing(tmp_path, capsys, monkeypatch):
    script = load_script()

    def missing(model_name):
        raise OSError("not cached")

    monkeypatch.setattr(script, "load_token_counter", missing)
    assert script.main([str(write_run(tmp_path))]) == 2
    printed = capsys.readouterr().out
    assert "CANNOT COUNT" in printed and "decoded text only" in printed


def test_the_script_says_plainly_when_the_run_names_no_model(tmp_path, capsys):
    script = load_script()
    results = fake_results()
    results["_run_metadata"] = {}
    assert script.main([str(write_run(tmp_path, results))]) == 2
    assert "does not name a model" in capsys.readouterr().out


def test_the_script_takes_a_model_override_and_the_cap(tmp_path, capsys, monkeypatch):
    script = load_script()
    seen = []
    monkeypatch.setattr(script, "load_token_counter", lambda model_name: seen.append(model_name) or count_words)
    script.main([str(write_run(tmp_path)), "--model", "other/model", "--cap", "100", "--configs", "A_nopass"])
    assert seen == ["other/model"] and "cap 100" in capsys.readouterr().out


def test_the_real_saved_penalty_1_05_run_with_the_real_qwen_tokenizer_if_it_is_there(capsys):
    saved = ROOT / "results" / "v13_n300"
    if not (saved / "experiment_results.json").exists():
        pytest.skip("results/v13_n300 is not in this checkout")
    script = load_script()
    try:
        script.load_token_counter("Qwen/Qwen2.5-7B-Instruct")
    except Exception:
        pytest.skip("the Qwen2.5 tokenizer is not in the local cache")
    assert script.main([str(saved), "--configs", "A_nopass", "A_nopass_audit_dropped", "A_nopass_audit_length_matched"]) == 0
    printed = capsys.readouterr().out
    assert "A_nopass: 300 questions, 900 turns" in printed
