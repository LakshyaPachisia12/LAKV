"""scripts/make_tables.py on fake result files in the real formats (tests/fake_results.py)."""
import csv
import os
import sys

import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
sys.path.insert(0, HERE)

import fake_results  # noqa: E402
import make_tables as mt  # noqa: E402
from harness.stats import exact_mcnemar_p, holm_adjust  # noqa: E402

N_BOOT = 200


@pytest.fixture
def results(tmp_path):
    matrix_dir = str(tmp_path / "matrix")
    grids_dir = str(tmp_path / "grids")
    fake_results.write_fake_results(matrix_dir, grids_dir)
    return matrix_dir, grids_dir


@pytest.fixture
def records(results):
    cells = mt.load_cells(results[0])
    return mt.build_matrix_records(cells, N_BOOT)


def find(records, cell, arm, view):
    matches = [r for r in records if r["cell"] == cell and r["arm"] == arm and r["view"] == view]
    assert len(matches) == 1
    return matches[0]


# ── reading ─────────────────────────────────────────────────────────────────────────────────────────────────────

def test_load_cells_reads_arm_names_from_the_rows(results):
    cells = mt.load_cells(results[0])
    assert set(cells) == {"chain_qwen25_hotpot", "longctx_qwen25", "fanin_qwen25_hotpot"}
    assert set(cells["chain_qwen25_hotpot"]) == set(fake_results.CORE_ARMS)   # real_text.jsonl is "real@text"


def test_load_cells_on_an_empty_folder(tmp_path):
    assert mt.load_cells(str(tmp_path)) == {}


def test_cell_info_tags_variants():
    row = {"params": {"layout": "chain", "model": "Qwen/Qwen3-8B", "dataset": "2wiki", "thinking": True,
                      "content_matched": True}}
    info = mt.cell_info("b1_x", {"real": [row]})
    assert info == {"cell": "b1_x", "layout": "chain", "model": "Qwen3-8B", "dataset": "2wiki",
                    "variant": "thinking, content-matched"}
    plain = mt.cell_info("chain_x", {"real": [{"params": {"layout": "chain", "model": "a/b", "dataset": "d"}}]})
    assert plain["variant"] == ""
    assert mt.cell_info("b5_fanin", {"real": [{"params": {"layout": "fanin", "model": "a/b",
                                                          "dataset": "d"}}]})["variant"] == "B5 isolation"


def test_scored_outcomes_drops_unscored_and_finds_timeouts():
    rows = [{"qid": 0, "correct": 1, "hit_limit_agent2": False},
            {"qid": 1, "correct": 1, "hit_limit_agent0": True},
            {"qid": 2, "correct": None},
            {"qid": 3, "correct": 0, "hit_limit_agent1": None}]
    outcomes, timeouts = mt.scored_outcomes(rows)
    assert outcomes == {0: 1, 1: 1, 3: 0}
    assert timeouts == {1}


def test_view_outcomes():
    outcomes = {0: 1, 1: 1, 2: 0}
    assert mt.view_outcomes(outcomes, {1}, "wrong") == {0: 1, 1: 0, 2: 0}
    assert mt.view_outcomes(outcomes, {1}, "excluded") == {0: 1, 2: 0}
    with pytest.raises(ValueError):
        mt.view_outcomes(outcomes, set(), "other")


def test_order_arms_puts_known_arms_first():
    assert mt.order_arms({"zeroed", "real", "shift_control", "none", "real@text"}) == [
        "real", "real@text", "none", "zeroed", "shift_control"]


# ── records ─────────────────────────────────────────────────────────────────────────────────────────────────────

def test_accuracy_is_counted_by_hand(records):
    assert find(records, "chain_qwen25_hotpot", "real", "wrong")["accuracy"] == pytest.approx(75.0)
    assert find(records, "chain_qwen25_hotpot", "none", "wrong")["accuracy"] == pytest.approx(20.0)
    assert find(records, "chain_qwen25_hotpot", "zeroed", "wrong")["accuracy"] == 0.0
    assert find(records, "chain_qwen25_hotpot", "real@text", "wrong")["accuracy"] == pytest.approx(72.5)


def test_limit_hits_are_counted_two_ways(records):
    wrong_view = find(records, "chain_qwen25_hotpot", "random", "wrong")
    excluded_view = find(records, "chain_qwen25_hotpot", "random", "excluded")
    assert wrong_view["limit_hits"] == excluded_view["limit_hits"] == 20
    assert wrong_view["n"] == 40 and wrong_view["accuracy"] == pytest.approx(5.0)    # questions 1 and 21 are right
    assert excluded_view["n"] == 20 and excluded_view["accuracy"] == pytest.approx(10.0)


def test_pair_counts_and_p_match_the_stats_module(records):
    none = find(records, "chain_qwen25_hotpot", "none", "wrong")
    assert (none["real_only"], none["arm_only"], none["n_pairs"]) == (24, 2, 40)
    assert none["p_exact"] == pytest.approx(exact_mcnemar_p(24, 2))
    wrong = find(records, "chain_qwen25_hotpot", "wrong", "wrong")
    assert (wrong["real_only"], wrong["arm_only"]) == (26, 0)


def test_excluded_view_pairs_only_questions_where_neither_arm_hit_a_limit(records):
    random_arm = find(records, "chain_qwen25_hotpot", "random", "excluded")
    assert random_arm["n_pairs"] == 20
    assert (random_arm["real_only"], random_arm["arm_only"]) == (18, 0)


def test_the_real_arm_has_no_comparison_with_itself(records):
    real = find(records, "chain_qwen25_hotpot", "real", "wrong")
    assert real.get("p_exact") is None and real.get("p_holm") is None


def test_difference_is_arm_minus_real(records):
    none = find(records, "chain_qwen25_hotpot", "none", "wrong")
    assert none["diff_vs_real"] == pytest.approx(20.0 - 75.0)
    assert none["diff_ci_low"] <= none["diff_vs_real"] <= none["diff_ci_high"]


def test_holm_family_is_per_layout_and_view(records):
    chain = [r for r in records if r["layout"] == "chain" and r["view"] == "wrong" and r.get("p_exact") is not None]
    # 5 non-real arms in the core cell + 2 in the long-context cell
    assert len(chain) == 7
    expected = holm_adjust([r["p_exact"] for r in chain])
    assert [r["p_holm"] for r in chain] == pytest.approx(expected)
    assert all(r["p_holm"] >= r["p_exact"] for r in chain)
    assert chain[0]["holm_family"] == "chain/wrong (7 comparisons)"
    fanin = [r for r in records if r["layout"] == "fanin" and r["view"] == "wrong" and r.get("p_exact") is not None]
    assert len(fanin) == 2
    assert fanin[0]["holm_family"] == "fanin/wrong (2 comparisons)"


def test_fanin_one_child_arm_by_hand(records):
    arm = find(records, "fanin_qwen25_hotpot", "one_child_wrong_c0", "wrong")
    assert (arm["real_only"], arm["arm_only"]) == (5, 0)
    assert arm["p_exact"] == pytest.approx(2 / 32)


def test_only_the_longctx_cell_has_cluster_cis(records):
    longctx = find(records, "longctx_qwen25", "real", "wrong")
    assert longctx["cluster_ci_low"] is not None
    assert longctx["cluster_ci_low"] <= longctx["accuracy"] <= longctx["cluster_ci_high"]
    assert find(records, "chain_qwen25_hotpot", "real", "wrong").get("cluster_ci_low") is None


def test_accuracy_fields_with_no_questions():
    assert mt.accuracy_fields({}, None, 10) == {"accuracy": None}


def test_unscored_questions_are_left_out(tmp_path):
    matrix_dir = str(tmp_path / "m")
    params = {"model": "a/b", "dataset": "hotpotqa", "layout": "chain"}
    fake_results.write_cell(matrix_dir, "c", params, ["real", "none"], none_scored={0, 1, 2})
    found = mt.build_matrix_records(mt.load_cells(matrix_dir), N_BOOT)
    real = find(found, "c", "real", "wrong")
    assert real["n"] == 37
    assert find(found, "c", "none", "wrong")["n_pairs"] == 37


# ── LaTeX ───────────────────────────────────────────────────────────────────────────────────────────────────────

def test_latex_escape():
    assert mt.latex_escape("one_child_wrong_c0") == "one\\_child\\_wrong\\_c0"
    assert mt.latex_escape("real@text") == "real\\texttt{@}text"
    assert mt.latex_escape("a&b%c#") == "a\\&b\\%c\\#"


def test_format_p():
    assert mt.format_p(None) == ""
    assert mt.format_p(0.0004) == "$<$0.001"
    assert mt.format_p(0.0625) == "0.062" or mt.format_p(0.0625) == "0.063"


def test_entry_text_shows_accuracy_counts_and_holm_p(records):
    none = find(records, "chain_qwen25_hotpot", "none", "wrong")
    text = mt.entry_text(none)
    assert "20.0 [" in text
    assert "24/2" in text
    assert "$p_H$" in text
    assert mt.entry_text(None) == "--"
    real = mt.entry_text(find(records, "chain_qwen25_hotpot", "real", "wrong"))
    assert "$p_H$" not in real


def test_entry_text_for_longctx_shows_the_cluster_ci(records):
    assert "cluster [" in mt.entry_text(find(records, "longctx_qwen25", "real", "wrong"))


def test_table_has_one_row_per_cell_and_a_column_per_arm(records):
    tex = mt.build_table_tex("chain", "wrong", records)
    assert "\\toprule" in tex and "\\bottomrule" in tex
    row_lines = [line for line in tex.splitlines() if line.endswith(" \\\\")]
    assert len(row_lines) == 1 + 2   # header row + two chain cells
    assert "Qwen2.5-7B-Instruct, hotpotqa" in tex
    assert "Qwen2.5-7B-Instruct, longctx" in tex
    assert "real\\texttt{@}text" in tex
    assert "--" in tex   # the long-context cell has no zeroed arm
    assert "Holm family: the 7 arm-vs-real comparisons of this table" in tex
    assert "limit hits counted as wrong" in tex
    assert "cluster CI" in tex


def test_table_caption_for_the_excluded_view_and_without_clusters(records):
    tex = mt.build_table_tex("fanin", "excluded", records)
    assert "limit hits excluded" in tex
    assert "neither arm hit a limit" in tex
    assert "cluster CI" not in tex
    assert "one\\_child\\_wrong\\_c0" in tex


def test_write_tables_makes_one_file_per_layout_and_view(records, tmp_path):
    paths = mt.write_tables(records, str(tmp_path))
    names = sorted(os.path.basename(p) for p in paths)
    assert names == ["table_chain_excluded.tex", "table_chain_wrong.tex",
                     "table_fanin_excluded.tex", "table_fanin_wrong.tex"]
    for path in paths:
        assert os.path.getsize(path) > 0


# ── grids and plots ─────────────────────────────────────────────────────────────────────────────────────────────

def test_grid_point_outcomes_averages_seeds_and_skips_none():
    rows = [{"question_ids": [0, 1, 2], "correct": [1, 0, None]},
            {"question_ids": [0, 1, 2], "correct": [0, 0, 1]}]
    assert mt.grid_point_outcomes(rows) == {0: 0.5, 1: 0.0, 2: 1.0}


def test_grid_points_group_by_x_and_series(results):
    rows = mt.load_grids(results[1])["c1_dose_fake"]
    points = mt.grid_points(rows, "frac_zeroed", "mask_damaged")
    assert len(points) == 6
    by_key = {(p["x"], p["series"]): p for p in points}
    assert len(by_key[(0.0, "False")]["outcomes"]) == 20


def test_x_sort_key_puts_numbers_before_words():
    assert sorted([2, "all_passages", 0, 1], key=mt.x_sort_key) == [0, 1, 2, "all_passages"]


def test_grid_kind_of():
    assert mt.grid_kind_of("c1_dose_qwen25")[0] == "frac_zeroed"
    assert mt.grid_kind_of("c2_need_qwen25")[0] == "hidden_gold"
    assert mt.grid_kind_of("something_else") is None


def test_load_grids_skips_smoke_files(results):
    open(os.path.join(results[1], "c1_dose_fake.smoke.jsonl"), "w").write("{}\n")
    assert set(mt.load_grids(results[1])) == {"c1_dose_fake", "c2_need_fake"}


def test_grid_outputs_make_png_and_pdf_and_records(results, tmp_path):
    out = tmp_path / "paper"
    out.mkdir()
    grids = mt.load_grids(results[1])
    grid_recs, paths = mt.make_grid_outputs(grids, str(out), N_BOOT)
    names = sorted(os.path.basename(p) for p in paths)
    assert names == ["c1_dose_fake.pdf", "c1_dose_fake.png", "c2_need_fake.pdf", "c2_need_fake.png"]
    assert all(os.path.getsize(p) > 1000 for p in paths)
    assert len(grid_recs) == 6 + 12
    c1_start = [r for r in grid_recs if r["table"] == "c1_dose_fake" and r["_x"] == 0.0 and r["_series"] == "False"]
    assert c1_start[0]["accuracy"] == pytest.approx(100.0)   # 20 of 20 right at no damage


# ── CSV and the whole script ────────────────────────────────────────────────────────────────────────────────────

def test_write_csv_has_every_record(records, results, tmp_path):
    grid_recs, _ = mt.make_grid_outputs(mt.load_grids(results[1]), str(tmp_path), N_BOOT)
    path = str(tmp_path / "all.csv")
    mt.write_csv(records + grid_recs, path)
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(records) + len(grid_recs)
    assert list(rows[0].keys()) == mt.CSV_COLUMNS
    assert {row["source"] for row in rows} == {"matrix", "grid"}
    none = [r for r in rows if r["cell"] == "chain_qwen25_hotpot" and r["arm"] == "none" and r["view"] == "wrong"][0]
    assert none["real_only"] == "24" and none["arm_only"] == "2"


def test_main_writes_everything(results, tmp_path, monkeypatch):
    out = str(tmp_path / "paper")
    monkeypatch.setattr(sys, "argv", ["make_tables.py", "--matrix_dir", results[0], "--grids_dir", results[1],
                                      "--out", out, "--n_boot", str(N_BOOT)])
    mt.main()
    files = set(os.listdir(out))
    assert {"table_chain_wrong.tex", "table_chain_excluded.tex", "table_fanin_wrong.tex", "all_results.csv",
            "c1_dose_fake.png", "c1_dose_fake.pdf", "c2_need_fake.png", "c2_need_fake.pdf"} <= files


def test_main_with_no_results_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["make_tables.py", "--matrix_dir", str(tmp_path / "a"),
                                      "--grids_dir", str(tmp_path / "b"), "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit):
        mt.main()
