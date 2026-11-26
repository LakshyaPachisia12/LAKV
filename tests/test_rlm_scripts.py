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


def test_power_c8_observed_rates():
    pc = _load("power_c8")
    audit = {"vs_real": {"none": {"as_wrong": {"a_only": 5, "b_only": 1, "n": 50}},
                         "wrong (length-matched)": {"as_wrong": {"a_only": 2, "b_only": 2, "n": 48}}}}
    rows = pc.observed_rates(audit)
    assert rows[0]["d"] == 0.12
    assert rows[1]["d"] == 4 / 48
    assert rows[0]["d_low"] < 0.12 < rows[0]["d_high"]


def test_power_c8_scenario_cell_and_text():
    pc = _load("power_c8")
    assert pc.scenario_cell(0.05, 0.10, seed=0) == {"feasible": False}
    assert pc.cell_text({"feasible": False}).startswith("impossible")
    cell = pc.scenario_cell(0.2, 0.10, seed=0)
    assert cell["exact_power"] >= 0.8
    assert cell_text_has_n(pc, cell)


def cell_text_has_n(pc, cell):
    return pc.cell_text(cell).startswith(str(cell["n"]))


def test_power_c8_render_states_small_sample():
    pc = _load("power_c8")
    observed = [{"label": "real vs none", "b": 5, "c": 1, "n": 50, "d": 0.12, "d_low": 0.045, "d_high": 0.243}]
    table = [{"label": "real vs none", "d_name": "observed", "d": 0.12, "cells": [{"feasible": False}] * 4}]
    text = pc.render(observed, table)
    assert "small sample" in text
    assert "| real vs none | 50 | 5 | 1 | 0.120 | [0.045, 0.243] |" in text
