"""scripts/estimate_hours.py: every function, on a tiny fake matrix and on the real configs/matrix.yaml."""
import os
import sys

import pytest
import yaml

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import estimate_hours as eh  # noqa: E402

COSTS = eh.chain_costs()


def fake_matrix():
    return {
        "machines": {"A": "a", "B": "b"},
        "models": {"qwen25": {"name": "Qwen/Qwen2.5-7B-Instruct", "machine": "A"},
                   "qwen3_4b": {"name": "Qwen/Qwen3-4B", "machine": "B"}},
        "tuning": [{"model": "qwen25", "mode": "full", "est_hours": 7},
                   {"model": "qwen3_4b", "mode": "light", "inherit": "qwen25", "est_hours": 2}],
        "cells": [
            {"id": "c_small", "tier": 1, "model": "qwen25", "layout": "chain", "dataset": "hotpotqa", "n": 10,
             "arms": ["real", "none", "wrong"], "est_hours": 1},
        ],
    }


def test_chain_costs_from_the_smoke_numbers():
    assert COSTS["real"] == 8.9
    assert COSTS["none"] == 8.9
    assert COSTS["zeroed"] == 19.0
    assert COSTS["random"] == 37.6
    assert COSTS["warmup_seconds"] == pytest.approx((22.1 - 8.9) * 5)
    # smoke wrong total 922 s minus 890 s of donor build = 32 s over 5 questions = 6.4, below none: floor applies
    assert COSTS["wrong_derived"] == pytest.approx(6.4)
    assert COSTS["wrong_floor_applied"] is True
    assert COSTS["wrong"] == 8.9


def test_chain_costs_keeps_the_derived_wrong_cost_when_it_is_credible():
    smoke = dict(eh.SMOKE_SECONDS, wrong=300.0)
    costs = eh.chain_costs(smoke=smoke)
    assert costs["wrong_derived"] == pytest.approx((300.0 * 5 - 890) / 5)
    assert costs["wrong_floor_applied"] is False
    assert costs["wrong"] == costs["wrong_derived"]


def test_arm_kind():
    assert eh.arm_kind("real") == "real"
    assert eh.arm_kind("random") == "random"
    assert eh.arm_kind("real@text") == "text"
    assert eh.arm_kind("wrong@text") == "text"
    assert eh.arm_kind("one_child_wrong_c0") == "wrong"
    assert eh.arm_kind("one_child_none_c1") == "none"
    assert eh.arm_kind("shift_control") == "real"
    with pytest.raises(ValueError):
        eh.arm_kind("invented_arm")


def test_arm_needs_donors():
    assert eh.arm_needs_donors("wrong")
    assert eh.arm_needs_donors("wrong@text")
    assert eh.arm_needs_donors("one_child_wrong_c1")
    assert not eh.arm_needs_donors("none")
    assert not eh.arm_needs_donors("real@text")


def test_model_factor_is_relative_to_qwen25():
    assert eh.model_factor("qwen25") == 1.0
    assert eh.model_factor("qwen3_4b") == pytest.approx(4.0 / 7.6)


def test_seconds_per_question_chain_and_fanin_use_the_chain_cost():
    chain = eh.seconds_per_question("zeroed", "chain", "hotpotqa", "qwen25", False, COSTS)
    fanin = eh.seconds_per_question("zeroed", "fanin", "hotpotqa", "qwen25", False, COSTS)
    assert chain == fanin == 19.0


def test_seconds_per_question_delegation_counts_generation_calls():
    seconds = eh.seconds_per_question("real", "delegation", "hotpotqa", "qwen25", False, COSTS)
    assert seconds == pytest.approx(8.9 / 3 * (7.72 + 1.38))


def test_seconds_per_question_model_longctx_and_thinking():
    small = eh.seconds_per_question("real", "chain", "hotpotqa", "qwen3_4b", False, COSTS)
    assert small == pytest.approx(8.9 * 4.0 / 7.6)
    longctx = eh.seconds_per_question("real", "chain", "longctx", "qwen25", False, COSTS)
    assert longctx == pytest.approx(8.9 + eh.LONGCTX_PREFILL_SECONDS)
    thinking = eh.seconds_per_question("real", "chain", "hotpotqa", "qwen25", True, COSTS)
    assert thinking == pytest.approx(8.9 * eh.THINKING["multiplier"])


def test_seconds_per_question_unknown_layout():
    with pytest.raises(ValueError):
        eh.seconds_per_question("real", "star", "hotpotqa", "qwen25", False, COSTS)


def test_cell_estimate_by_hand():
    matrix = fake_matrix()
    result = eh.cell_estimate(matrix["cells"][0], matrix, COSTS)
    assert result["arms"] == {"real": pytest.approx(89.0), "none": pytest.approx(89.0), "wrong": pytest.approx(89.0)}
    assert result["donor_build"] == pytest.approx(890.0)
    assert result["warmup"] == pytest.approx(66.0)
    assert result["total"] == pytest.approx(3 * 89.0 + 890.0 + 66.0)


def test_cell_estimate_without_a_wrong_arm_has_no_donor_build():
    matrix = fake_matrix()
    cell = dict(matrix["cells"][0], arms=["real", "none"])
    assert eh.cell_estimate(cell, matrix, COSTS)["donor_build"] == 0.0


def test_cell_with_two_wrong_arms_builds_donors_once():
    matrix = fake_matrix()
    cell = dict(matrix["cells"][0], arms=["real@text", "real", "wrong@text", "wrong"])
    assert eh.cell_estimate(cell, matrix, COSTS)["donor_build"] == pytest.approx(890.0)


def test_cell_estimate_n_override_and_machine_speed(monkeypatch):
    matrix = fake_matrix()
    cell = matrix["cells"][0]
    at_n_20 = eh.cell_estimate(cell, matrix, COSTS, n=20)
    assert at_n_20["arms"]["real"] == pytest.approx(178.0)
    monkeypatch.setitem(eh.MACHINE_SPEED, "A", 2.0)
    assert eh.cell_estimate(cell, matrix, COSTS)["arms"]["real"] == pytest.approx(44.5)


def test_tuning_seconds_full_and_light():
    matrix = fake_matrix()
    full = eh.tuning_seconds(matrix["tuning"][0], matrix, COSTS)
    assert full == pytest.approx(14 * 100 * (8.9 + 8.9) + 66.0)
    light = eh.tuning_seconds(matrix["tuning"][1], matrix, COSTS)
    factor = 4.0 / 7.6
    assert light == pytest.approx(3 * 100 * 17.8 * factor + 66.0 * factor)


def test_grid_combinations_and_kind():
    spec = {"fixed": {"arm": "real"}, "grid": {"frac_zeroed": [0.0, 0.2], "mask_damaged": [False, True]}}
    combos = eh.grid_combinations(spec)
    assert len(combos) == 4
    assert {"frac_zeroed": 0.2, "mask_damaged": True} in combos
    assert eh.grid_kind(spec["fixed"], {"frac_zeroed": 0.0}) == "real"
    assert eh.grid_kind(spec["fixed"], {"frac_zeroed": 0.2}) == "zeroed"
    assert eh.grid_kind({}, {"arm": "wrong"}) == "wrong"


def test_grid_estimate_by_hand():
    spec = {"n": 10, "seeds": [0], "fixed": {"model": "Qwen/Qwen2.5-7B-Instruct", "arm": "real"},
            "grid": {"frac_zeroed": [0.0, 0.2]}}
    # 10 questions at real (8.9) + 10 questions at zeroed (19.0) + warm-up 66
    seconds = eh.grid_estimate(spec, "qwen25", "A", COSTS)
    assert seconds == pytest.approx(89.0 + 190.0 + 66.0)


def test_grid_with_a_wrong_arm_builds_donors_once_for_the_whole_grid():
    spec = {"n": 10, "fixed": {"dataset": "hotpotqa"}, "grid": {"hidden_gold": [0, 1], "arm": ["real", "wrong"]}}
    seconds = eh.grid_estimate(spec, "qwen25", "A", COSTS)
    assert seconds == pytest.approx(4 * 89.0 + 890.0 + 66.0)


def test_model_key_for_name():
    matrix = fake_matrix()
    assert eh.model_key_for_name(matrix, "Qwen/Qwen3-4B") == "qwen3_4b"
    with pytest.raises(ValueError):
        eh.model_key_for_name(matrix, "nobody/model")


def test_plan_items_and_machine_totals():
    items = eh.plan_items(fake_matrix(), COSTS)
    assert [item["id"] for item in items] == ["tuning_qwen25", "tuning_qwen3_4b", "c_small"]
    totals = eh.machine_totals(items, ["A", "B"])
    assert set(totals["A"]) == {"tuning", "tier 1"}
    assert set(totals["B"]) == {"tuning"}
    assert totals["A"]["tier 1"] == pytest.approx((3 * 89.0 + 890.0 + 66.0) / 3600)


def long_cell_items(n_cell, tier=3):
    cell = {"id": "big", "tier": tier, "model": "qwen25", "layout": "chain", "dataset": "hotpotqa", "n": n_cell,
            "arms": ["real", "none"]}
    matrix = fake_matrix()
    matrix["cells"] = [cell]
    matrix["tuning"] = []
    return eh.plan_items(matrix, COSTS)


def test_cut_plan_fits_without_cuts():
    items = long_cell_items(300)
    plan = eh.cut_plan(items, "A", budget_hours=100)
    assert plan["fits"] and plan["steps"] == []


def test_cut_plan_lists_the_option_that_gets_under_budget():
    items = long_cell_items(300)
    full_hours = items[0]["hours"]
    smaller = items[0]["redo"](200)
    budget = (full_hours + smaller) / 2
    plan = eh.cut_plan(items, "A", budget_hours=budget)
    assert plan["fits"]
    assert len(plan["steps"]) == 1
    assert plan["steps"][0]["cells"] == ["big"]
    assert plan["steps"][0]["saved"] == pytest.approx(full_hours - smaller)
    assert items[0]["hours"] == full_hours   # nothing is changed in the input


def test_cut_plan_says_when_options_are_not_enough():
    items = long_cell_items(300)
    plan = eh.cut_plan(items, "A", budget_hours=0.01)
    assert not plan["fits"]


def test_cut_plan_skips_items_of_the_other_machine():
    items = long_cell_items(300)
    plan = eh.cut_plan(items, "B", budget_hours=0.0)
    assert plan["total"] == 0.0 and plan["steps"] == []


def test_break_even_speed(monkeypatch):
    assert eh.break_even_speed(480.0, "A", 480.0) == pytest.approx(1.0)
    monkeypatch.setitem(eh.MACHINE_SPEED, "B", 0.5)
    # 480 h at half speed is 240 h at the 4090 speed, so it fits 480 h down to 0.5x
    assert eh.break_even_speed(480.0, "B", 480.0) == pytest.approx(0.5)


def test_format_hours():
    assert eh.format_hours(4.0) == "4"
    assert eh.format_hours(11.54) == "11.5"
    assert eh.format_hours(0.04) == "0"
    assert eh.format_hours(7.25) == "7.2"


def test_update_est_hours_changes_only_est_hours():
    text = ("# comment est_hours\n"
            "  - {model: qwen25, mode: full, est_hours: 7}\n"
            "  - {id: c_small, tier: 1, model: qwen25, n: 10, est_hours: 1, overrides: {thinking: true}}\n"
            "  - {file: configs/grids/g.yaml, machine: A, tier: 3, est_hours: 12}\n")
    items = [
        {"kind": "tuning", "id": "t", "hours": 6.94, "source": {"model": "qwen25", "mode": "full"}},
        {"kind": "cell", "id": "c_small", "hours": 3.26, "source": {}},
        {"kind": "grid", "id": "g", "hours": 4.7, "source": {"file": "configs/grids/g.yaml"}},
    ]
    new = eh.update_est_hours(text, items)
    assert "est_hours: 6.9}" in new
    assert "est_hours: 3.3, overrides: {thinking: true}}" in new
    assert "est_hours: 4.7}" in new
    assert new.startswith("# comment est_hours\n")
    assert yaml.safe_load(new)  # still valid yaml


def test_update_est_hours_needs_exactly_one_line():
    item = {"kind": "cell", "id": "missing", "hours": 1.0, "source": {}}
    with pytest.raises(ValueError):
        eh.update_est_hours("  - {id: other, est_hours: 1}\n", [item])


def test_update_est_hours_keeps_crlf():
    text = "  - {id: c_small, est_hours: 1}\r\n"
    item = {"kind": "cell", "id": "c_small", "hours": 2.0, "source": {}}
    assert eh.update_est_hours(text, [item]) == "  - {id: c_small, est_hours: 2}\r\n"


# ── the real matrix ─────────────────────────────────────────────────────────────────────────────────────────────

def load_real_matrix():
    with open(os.path.join(ROOT, "configs", "matrix.yaml")) as f:
        return yaml.safe_load(f)


def test_every_arm_of_the_real_matrix_has_a_cost_kind():
    matrix = load_real_matrix()
    for cell in matrix["cells"]:
        for arm in cell["arms"]:
            kind = eh.arm_kind(arm)
            assert kind in COSTS
            assert kind in eh.DELEGATION_GENERATIONS


def test_real_matrix_plan_has_every_item_and_positive_hours():
    matrix = load_real_matrix()
    items = eh.plan_items(matrix, COSTS)
    assert len(items) == len(matrix["tuning"]) + len(matrix["cells"]) + len(matrix.get("grids", []))
    assert all(item["hours"] > 0 for item in items)


def test_real_matrix_est_hours_can_be_rewritten_and_still_parses():
    path = os.path.join(ROOT, "configs", "matrix.yaml")
    with open(path, newline="") as f:
        text = f.read()
    matrix = yaml.safe_load(text)
    items = eh.plan_items(matrix, COSTS)
    new_matrix = yaml.safe_load(eh.update_est_hours(text, items))
    by_id = {item["id"]: item for item in items}
    for cell in new_matrix["cells"]:
        assert cell["est_hours"] == pytest.approx(by_id[cell["id"]]["hours"], abs=0.051)
