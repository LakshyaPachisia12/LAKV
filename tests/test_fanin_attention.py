"""scripts/fanin_attention.py (X3 mechanism probe). CPU only, with the tiny random model of the fan-in tests."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))

import fanin_attention as fa  # noqa: E402
from test_fanin_v2 import make_pipe, passages, question  # noqa: E402


def eager_pipe():
    pipe = make_pipe()
    pipe.model.set_attn_implementation("eager")
    return pipe


def logged_row(pipe, index=0):
    result = pipe.run(question(index), passages(index))
    return {"qid": index, "gold": "x", "question": question(index), "agents": result.agents}


def test_gold_group():
    kids = [{"output": "It was Paris."}, {"output": "London"}]
    assert fa.gold_group(kids, "Paris") == "child0"
    assert fa.gold_group(kids, "london") == "child1"
    assert fa.gold_group([{"output": "Paris"}, {"output": "paris!"}], "Paris") == "both"
    assert fa.gold_group(kids, "Rome") == "neither"
    assert fa.gold_group(kids, "yes") == "yesno"


def test_block_masses_split_the_row_into_child0_child1_own():
    weights = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25]])
    out = fa.block_masses(weights, [1, 2])
    assert out["mass_child0"] == pytest.approx([0.1, 0.25])
    assert out["mass_child1"] == pytest.approx([0.5, 0.5])
    assert out["mass_own"] == pytest.approx([0.4, 0.25])


def test_measure_gives_masses_that_sum_to_one_for_every_strategy_and_layer():
    pipe = eager_pipe()
    row = logged_row(pipe)
    result = fa.measure(pipe, row, list(fa.STRATEGIES))
    assert set(result["strategies"]) == set(fa.STRATEGIES)
    for name, masses in result["strategies"].items():
        for layer in range(len(masses["mass_child0"])):
            for head in range(len(masses["mass_child0"][layer])):
                total = sum(masses[key][layer][head] for key in ("mass_child0", "mass_child1", "mass_own"))
                assert total == pytest.approx(1.0, abs=1e-4), name


def test_strategies_that_move_positions_change_the_masses():
    pipe = eager_pipe()
    result = fa.measure(pipe, logged_row(pipe), ["concat", "right_aligned", "block_bias_b2"])
    concat = result["strategies"]["concat"]["mass_child0"]
    assert concat != result["strategies"]["right_aligned"]["mass_child0"]
    assert concat != result["strategies"]["block_bias_b2"]["mass_child0"]


def test_summarize_reports_every_strategy_and_group():
    pipe = eager_pipe()
    rows = [fa.measure(pipe, logged_row(pipe, i), ["concat", "right_aligned"]) for i in range(2)]
    summary = fa.summarize(rows, ["concat", "right_aligned"])
    assert summary["n"] == 2 and set(summary["by_strategy"]) == {"concat", "right_aligned"}
    for entry in summary["by_strategy"].values():
        assert 0.0 <= entry["mass_child0"] <= 1.0
