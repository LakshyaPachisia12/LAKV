"""CPU tests for helper functions in scripts/timeout_audit.py and scripts/compare_nocache_runs.py."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rec(idx, question="q", em=False, timeout=False):
    return {"idx": idx, "question": question, "em": em, "hit_max_turns": timeout}


def test_fmt_and_fmt_p():
    ta = _load("timeout_audit")
    assert ta.fmt(None) == "n/a"
    assert ta.fmt(12.345) == "12.3"
    assert ta.fmt_p(0.5) == "0.5000"
    assert ta.fmt_p(1.5e-8) == "1.5e-08"


def test_rerun_is_identical():
    ta = _load("timeout_audit")
    same = {"ladder": {"kv": [_rec(0, em=True)]}, "rerun": {"kv": [_rec(0, em=True)]}}
    assert ta.rerun_is_identical(same)
    changed = {"ladder": {"kv": [_rec(0, em=True)]}, "rerun": {"kv": [_rec(0, timeout=True)]}}
    assert not ta.rerun_is_identical(changed)


def test_questions_match_counts_mismatches():
    ta = _load("timeout_audit")
    channels = {name: [_rec(0, "q0"), _rec(1, "q1")] for _n, _s, name in ta.ARMS if _s == "ladder"}
    sources = {"ladder": channels,
               "dropped": {"kv_audit_dropped": [_rec(0, "q0"), _rec(1, "DIFFERENT")]},
               "lm": {"kv_audit_length_matched": [_rec(0, "q0"), _rec(99, "out of range")]}}
    assert ta.questions_match(sources) == 1


def test_compare_nocache_render_contains_counts():
    cn = _load("compare_nocache_runs")
    result = {"n_old": 100, "n_new": 100, "n_shared": 100, "same_question": 100,
              "same_all_hop_texts": 99, "same_raw_answer": 98, "label_differs": 1,
              "old_correct": 20, "new_correct": 21, "differing_raw_idx": [4, 7]}
    code = [{"block": "PROMPT_SETS", "found": True, "identical": True}]
    text = cn.render(result, code, "abc123 2026-10-06", False, None)
    assert cn.HEADING in text
    assert "| Same final raw answer | 98 |" in text
    assert "| Accuracy, n=300 run's first 100 | 21/100 |" in text
    assert "| PROMPT_SETS | True | True |" in text
