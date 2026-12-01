"""The search scripts around run_condition: blocked conditions are reported, and None (not scored) is never a wrong answer."""

import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "search"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

sys.path.insert(0, ROOT)

import hp_common  # noqa: E402
import plot_results  # noqa: E402
import run_matrix  # noqa: E402
import search_optuna  # noqa: E402
import sweep_grid  # noqa: E402
from harness import condition_runner  # noqa: E402
from harness.condition_plan import make_plan  # noqa: E402

MODEL = "Qwen/Qwen2.5-7B-Instruct"
SETTINGS = {"prompt_template": "v2_neutral_a", "max_new_tokens": 512, "few_shot": 0}


@pytest.fixture(autouse=True)
def work_in_a_temp_folder(tmp_path, monkeypatch):
    """Results and donor pools go to a temp folder. These tests use real model names, so without this a finished
    test cell would delete real pools."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(condition_runner, "POOL_ROOT", tmp_path / "pools")


def make_pool(params):
    """A finished (but empty) on-demand pool for these params."""
    plan = make_plan(params)
    folder = condition_runner.donor_pool_dir(plan, condition_runner.POOL_ROOT, "on_demand")
    folder = folder / "A_nopass" / "length_matched"
    folder.mkdir(parents=True)
    (folder / "index.json").write_text("{}")
    return folder


def make_cell(**changes):
    cell = {"id": "cell", "tier": 1, "dataset": "hotpotqa", "layout": "chain", "n": 2, "arms": ["real", "wrong@text"]}
    cell.update(changes)
    return cell


def write_frozen(text, cache):
    os.makedirs("configs/frozen")
    with open(hp_common.frozen_path(MODEL), "w") as f:
        json.dump({"text": text, "cache": cache}, f)


def test_run_condition_calls_the_real_harness(monkeypatch):
    monkeypatch.setattr(condition_runner, "run_on_real_harness", lambda *args: args)
    assert hp_common.run_condition({"arm": "real"}, [1], 2) == ({"arm": "real"}, [1], 2)


def test_run_cell_reports_blocked_arms_and_saves_none_once(monkeypatch):
    calls = []

    def fake_run(_params, question_ids, seed):
        calls.append(question_ids)
        return [1, None]

    monkeypatch.setattr(run_matrix, "run_condition", fake_run)
    assert run_matrix.run_cell(make_cell(), MODEL, smoke=True, dry_run=False) == ["cell / wrong@text"]
    rows = hp_common.load_rows("results/matrix_smoke/cell/real.jsonl")
    assert [(row["qid"], row["correct"]) for row in rows] == [(0, 1), (1, None)]

    run_matrix.run_cell(make_cell(), MODEL, smoke=True, dry_run=False)
    assert calls == [[0, 1]]   # nothing is run again, not even the question that could not be scored


def wrong_arm_params():
    return dict(SETTINGS, model=MODEL, dataset="hotpotqa", layout="chain", relay="cache", arm="wrong",
                prompt_template=run_matrix.DEFAULT_SETTINGS["prompt_template"])


def test_a_finished_cell_deletes_its_pool(monkeypatch):
    pool = make_pool(wrong_arm_params())
    monkeypatch.setattr(run_matrix, "run_condition", lambda _params, ids, seed: [1] * len(ids))
    run_matrix.run_cell(make_cell(arms=["real", "wrong"]), MODEL, smoke=True, dry_run=False)
    assert not pool.exists()


def test_a_crashed_cell_keeps_its_pool_for_the_rerun(monkeypatch):
    pool = make_pool(wrong_arm_params())

    def crash(_params, _ids, seed):
        raise RuntimeError("crash")

    monkeypatch.setattr(run_matrix, "run_condition", crash)
    with pytest.raises(RuntimeError, match="crash"):
        run_matrix.run_cell(make_cell(arms=["wrong"]), MODEL, smoke=True, dry_run=False)
    assert pool.exists()


def test_a_dry_run_keeps_pools():
    pool = make_pool(wrong_arm_params())
    run_matrix.run_cell(make_cell(arms=["wrong"]), MODEL, smoke=False, dry_run=True)
    assert pool.exists()


def test_dry_run_runs_nothing(monkeypatch):
    monkeypatch.setattr(run_matrix, "run_condition", lambda *_args: pytest.fail("ran a condition"))
    assert run_matrix.run_cell(make_cell(), MODEL, smoke=False, dry_run=True) == ["cell / wrong@text"]


def test_a_content_matched_cell_needs_equal_text_and_cache_settings():
    cell = make_cell(overrides={"content_matched": True})
    write_frozen(dict(SETTINGS, max_new_tokens=256), SETTINGS)
    with pytest.raises(ValueError, match="differ"):
        run_matrix.check_content_matched_settings(cell, MODEL, allow_default=False)
    run_matrix.check_content_matched_settings(make_cell(), MODEL, allow_default=False)


def test_a_content_matched_cell_accepts_equal_settings():
    write_frozen(SETTINGS, SETTINGS)
    cell = make_cell(overrides={"content_matched": True})
    run_matrix.check_content_matched_settings(cell, MODEL, allow_default=False)


def test_a_sweep_runs_what_it_can_then_reports_what_it_could_not(monkeypatch):
    write_frozen(SETTINGS, SETTINGS)
    pool = make_pool(dict(wrong_arm_params(), **SETTINGS))
    grid_file = os.path.join(ROOT, "configs", "grids", "c1_dose_qwen25.yaml")
    monkeypatch.setattr(sys, "argv", ["sweep_grid.py", grid_file, "--smoke"])
    monkeypatch.setattr(sweep_grid, "run_condition", lambda _params, ids, _seed: [1, 0, None, 1, 1])
    with pytest.raises(SystemExit, match="4 combinations"):
        sweep_grid.main()
    rows = hp_common.load_rows("results/grids/c1_dose_qwen25.smoke.jsonl")
    assert not pool.exists()
    assert len(rows) == 6
    assert all((row["n"], row["n_not_scored"], row["accuracy"]) == (4, 1, 0.75) for row in rows)


class FakeTrial:
    def suggest_categorical(self, _name, choices):
        return choices[0]

    def suggest_int(self, _name, low, _high, step=1):
        return low

    def report(self, _value, step):
        pass

    def should_prune(self):
        return False


def test_tuning_stops_when_a_question_could_not_be_scored(monkeypatch):
    objective = search_optuna.make_objective({"arm": "real"}, "full", None, [0, 1], 0)
    monkeypatch.setattr(search_optuna, "run_condition", lambda *_args: [1, 0])
    assert objective(FakeTrial()) == 0.5
    monkeypatch.setattr(search_optuna, "run_condition", lambda *_args: [1, None])
    with pytest.raises(RuntimeError, match="could not be scored"):
        objective(FakeTrial())


def test_the_matrix_summary_leaves_out_questions_that_were_not_scored(capsys):
    folder = "results/matrix/cell/"
    for qid, (real, wrong) in enumerate([(1, 0), (1, None), (0, 0)]):
        hp_common.append_row(folder + "real.jsonl", {"qid": qid, "correct": real})
        hp_common.append_row(folder + "wrong.jsonl", {"qid": qid, "correct": wrong})
        hp_common.append_row(folder + "zeroed.jsonl", {"qid": qid, "correct": None})
    plot_results.summarize_matrix("cell", smoke=False)
    lines = capsys.readouterr().out.splitlines()
    wrong_line = [line for line in lines if line.startswith("wrong")][0].split()
    assert wrong_line[1] == "2"                  # scored questions
    assert wrong_line[-3:-1] == ["1", "0"]       # discordant counts b and c
    assert any(line.startswith("zeroed") and "no scored questions" in line for line in lines)


def test_the_grid_plot_accepts_rows_with_none(tmp_path):
    hp_common.append_row("grid.jsonl", {"params": {"x": 1, "series": "a"}, "correct": [1, None, 0]})
    plot_results.plot_grid("grid.jsonl", "x", "series", "grid.png")
    assert (tmp_path / "grid.png").exists()
