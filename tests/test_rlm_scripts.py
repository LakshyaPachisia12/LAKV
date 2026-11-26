"""CPU tests for scripts/rlm_accuracy_pairs.py and scripts/timeout_holm.py helpers."""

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


def test_pair_rows_and_render():
    rp = _load("rlm_accuracy_pairs")
    data = {"none": ({0: 1, 1: 0, 2: 0}, {2}), "wrong (old padded)": ({0: 0, 1: 0, 2: 0}, {1, 2})}
    rows = rp.pair_rows(data, [("none", "wrong (old padded)")])
    assert rows[0]["as_wrong"]["a_only"] == 1 and rows[0]["as_wrong"]["n"] == 3
    assert rows[0]["excluded"]["n"] == 1
    text = rp.render(rows)
    assert "| none | wrong (old padded) | as_wrong | 3 | 33.3 | 0.0 | 1 | 0 | 1.0000 |" in text


def test_timeout_holm_render_and_fmt():
    th = _load("timeout_holm")
    assert th.fmt_p(0.5) == "0.5000"
    assert th.fmt_p(1e-6) == "1.0e-06"
    rows = [{"first": "zeroed", "second": "random", "n": 50, "timeout_rate_first": 72.0,
             "timeout_rate_second": 76.0, "b": 0, "c": 2, "p": 0.5, "p_holm": 1.0}]
    text = th.render(rows)
    assert th.HEADING in text
    assert "| zeroed | random | 50 | 72.0 | 76.0 | 0 | 2 | 0.5000 | 1.0000 | no |" in text


def test_timeout_holm_pairs_family():
    th = _load("timeout_holm")
    assert len(th.PAIRS) == 8
    assert ("zeroed", "random") in th.PAIRS
