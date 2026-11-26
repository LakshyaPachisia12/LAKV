"""CPU tests for harness/followup2.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.followup2 import (  # noqa: E402
    find_line,
    first_token_difference,
    hop_identity_counts,
    index_offsets,
    length_agreement,
    max_kv_relative_error,
    mismatch_summary,
    near_tie_fractions,
    stored_field_names,
    token_id_fields,
)


def test_find_line():
    source = "a\nb = 1\n  stream = x\n"
    assert find_line(source, "stream = x") == 3
    assert find_line(source, "missing") is None


def test_token_id_fields_by_key_and_long_lists():
    row = {"idx": 1, "agent_prompts": ["text"], "gen_ids": [1, 2, 3], "deep": {"x": list(range(30))}}
    found = token_id_fields(row)
    assert "gen_ids" in found
    assert "deep.x" in found
    assert token_id_fields({"idx": 1, "scores": [0.5, 0.7], "texts": ["a"]}) == []


def test_stored_field_names():
    assert stored_field_names({"b": 1, "a": 2}) == ["a", "b"]


def _gate(idx, divs):
    return {"idx": idx, "intermediate_first_divergence": divs, "hop_comparisons": []}


def test_index_offsets():
    gate_rows = [_gate(13, [None, 126]), _gate(19, [None, 79]), _gate(43, [None, None])]
    margin_rows = [{"idx": 13, "hop": 1, "index": 127}, {"idx": 19, "hop": 1, "index": 79},
                   {"idx": 43, "hop": 2, "index": 7}]
    offsets = index_offsets(gate_rows, margin_rows)
    assert [o["offset"] for o in offsets] == [1, 0, None]
    assert offsets[0]["gate_index_same_hop"] == 126
    assert offsets[2]["gate_index_same_hop"] is None


def test_mismatch_summary():
    summary = mismatch_summary([{"chosen_vs_generated_mismatches": 4}, {"chosen_vs_generated_mismatches": 0},
                                {"chosen_vs_generated_mismatches": 1}])
    assert summary == {"values": [4, 0, 1], "n_rows": 3, "total": 5, "n_rows_with_any": 2}


def test_near_tie_fractions_with_and_without_exclusion():
    rows = [{"idx": 19, "hop": 1, "text_margin": 0.125}, {"idx": 22, "hop": 1, "text_margin": 0.125},
            {"idx": 13, "hop": 1, "text_margin": 13.9}, {"idx": 43, "hop": 2, "text_margin": 15.2},
            {"idx": 5, "hop": None}]
    both = near_tie_fractions(rows, exclude_idx=None)
    assert (both["n"], both["n_near_tie"]) == (4, 2)
    without = near_tie_fractions(rows, exclude_idx=43)
    assert (without["n"], without["n_near_tie"]) == (3, 2)
    assert without["fraction"] == pytest.approx(2 / 3)
    assert near_tie_fractions([], None)["fraction"] is None


def test_gate_row_statistics():
    comps = [{"hop": 1, "length_ok": True, "stream_len": 10, "injected_len": 10, "kv": {"relative_error": 1e-3}},
             {"hop": 2, "length_ok": True, "stream_len": 20, "injected_len": 21, "kv": {"relative_error": 5e-4}}]
    rows = [{"idx": 0, "hop_comparisons": comps, "intermediate_first_divergence": [None, 5]},
            {"idx": 1, "hop_comparisons": comps[:1], "intermediate_first_divergence": [None, None]}]
    assert max_kv_relative_error(rows) == 1e-3
    assert length_agreement(rows) == {"n_hops": 3, "n_length_ok": 2}
    assert hop_identity_counts(rows) == {"hop0_identical": 2, "hop1_identical": 1, "n_questions": 2}
    assert max_kv_relative_error([{"hop_comparisons": [], "idx": 0, "intermediate_first_divergence": []}]) is None


def test_first_token_difference():
    assert first_token_difference([1, 2, 3], [1, 2, 3]) is None
    assert first_token_difference([1, 2, 3], [1, 9, 3]) == 1
    assert first_token_difference([1, 2], [1, 2, 3]) == 2
