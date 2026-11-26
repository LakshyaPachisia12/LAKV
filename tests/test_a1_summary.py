"""summarize() of scripts/a1_cache_equals_text.py on fake rows (no model needed)."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load_script():
    spec = importlib.util.spec_from_file_location("a1_script", ROOT / "scripts" / "a1_cache_equals_text.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(top1, top1_dec, kl, same=True, penalty=1.0):
    comp = {"hop": 1, "length_ok": True,
            "logits": {"n_positions": 100, "top1_agree": top1, "n_decisive": 60,
                       "top1_agree_decisive": top1_dec, "mean_kl": kl, "max_abs_diff": 0.5},
            "kv": {"relative_error": 1e-3}}
    return {"same_parsed_answer": same, "same_raw_answer": same, "top1_agree_min": top1_dec,
            "n_continuity_problems": 0, "n_length_problems": 0, "hop_comparisons": [comp],
            "cache_arm": {"correct": 1}, "text_arm": {"correct": 1},
            "meta": {"repetition_penalty": penalty}}


def test_summary_reports_both_top1_numbers_and_penalty():
    script = _load_script()
    rows = [_row(0.97, 1.0, 0.004) for _ in range(10)]
    summary = script.summarize(rows)
    assert summary["verdict"]["passed"]
    assert summary["repetition_penalty"] == 1.0
    assert summary["pass_rule"]["decisive_margin_logits"] == 1.0
    assert summary["top1_agreement"]["top1_agree_all_positions"] == pytest.approx(0.97)
    assert summary["top1_agreement"]["top1_agree_decisive_positions"] == pytest.approx(1.0)


def test_summary_fails_on_kl_above_frozen_limit():
    script = _load_script()
    rows = [_row(1.0, 1.0, 0.004) for _ in range(10)]
    rows[0] = _row(1.0, 1.0, script.MAX_MEAN_KL_NATS * 2)
    assert not script.summarize(rows)["verdict"]["passed"]


def test_frozen_constants_have_agreed_values():
    script = _load_script()
    assert script.DECISIVE_MARGIN_LOGITS == 1.0
    assert script.MIN_TOP1_AGREEMENT_DECISIVE == 0.99
    assert script.MIN_ANSWER_AGREEMENT == 0.95
    assert script.MAX_MEAN_KL_NATS == 0.05


def test_mixed_penalties_are_listed():
    script = _load_script()
    rows = [_row(1.0, 1.0, 0.0, penalty=1.0), _row(1.0, 1.0, 0.0, penalty=1.05)]
    assert script.summarize(rows)["repetition_penalty"] == [1.0, 1.05]


def test_rows_have_decisive_fields():
    script = _load_script()
    assert script.rows_have_decisive_fields([_row(1.0, 1.0, 0.0)])
    old = _row(1.0, 1.0, 0.0)
    del old["hop_comparisons"][0]["logits"]["top1_agree_decisive"]
    assert not script.rows_have_decisive_fields([old])


def test_read_rows_skips_blank_lines(tmp_path):
    script = _load_script()
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
    assert script.read_rows(path) == [{"a": 1}, {"a": 2}]
