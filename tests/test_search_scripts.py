"""The search scripts around run_condition: blocked conditions are reported, and None (not scored) is never a wrong answer."""

import json
import os
import sys

import optuna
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
SETTINGS = {"prompt_template": "v2_neutral_b", "max_new_tokens": 512, "few_shot": 0}


@pytest.fixture(autouse=True)
def work_in_a_temp_folder(tmp_path, monkeypatch):
    """Results and donor pools go to a temp folder. These tests use real model names, so without this a finished
    test cell would delete real pools."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(condition_runner, "POOL_ROOT", tmp_path / "pools")


def result(score, hits=(False, False, False)):
    """One entry of run_condition_results()."""
    flags = {f"hit_limit_agent{agent}": hit for agent, hit in enumerate(hits)}
    return dict(flags, score=score)


def saved_row(qid, score, hits=(False, False, False)):
    """One line of a matrix results file."""
    row = result(score, hits)
    row["correct"] = row.pop("score")
    return dict(row, qid=qid)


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
    calls = []

    def fake_harness(*args):
        calls.append(args)
        return [result(1), result(None)]

    monkeypatch.setattr(condition_runner, "run_on_real_harness", fake_harness)
    assert hp_common.run_condition({"arm": "real"}, [1, 2], 3) == [1, None]
    assert hp_common.run_condition_results({"arm": "real"}, [1, 2], 3) == [result(1), result(None)]
    assert calls == [({"arm": "real"}, [1, 2], 3)] * 2


def test_run_cell_reports_blocked_arms_and_saves_none_once(monkeypatch):
    calls = []

    def fake_run(_params, question_ids, seed):
        calls.append(question_ids)
        return [result(1, hits=(False, False, True)), result(None)]

    monkeypatch.setattr(run_matrix, "run_condition_results", fake_run)
    assert run_matrix.run_cell(make_cell(), MODEL, smoke=True, dry_run=False) == ["cell / wrong@text"]
    rows = hp_common.load_rows("results/matrix_smoke/cell/real.jsonl")
    assert [(row["qid"], row["correct"]) for row in rows] == [(0, 1), (1, None)]
    assert [row["hit_limit_agent2"] for row in rows] == [True, False]

    run_matrix.run_cell(make_cell(), MODEL, smoke=True, dry_run=False)
    assert calls == [[0, 1]]   # nothing is run again, not even the question that could not be scored


def wrong_arm_params():
    return dict(SETTINGS, model=MODEL, dataset="hotpotqa", layout="chain", relay="cache", arm="wrong",
                prompt_template=run_matrix.DEFAULT_SETTINGS["prompt_template"])


def test_a_finished_cell_deletes_its_pool(monkeypatch):
    pool = make_pool(wrong_arm_params())
    monkeypatch.setattr(run_matrix, "run_condition_results", lambda _params, ids, seed: [result(1) for _ in ids])
    run_matrix.run_cell(make_cell(arms=["real", "wrong"]), MODEL, smoke=True, dry_run=False)
    assert not pool.exists()


def test_a_crashed_cell_keeps_its_pool_for_the_rerun(monkeypatch):
    pool = make_pool(wrong_arm_params())

    def crash(_params, _ids, seed):
        raise RuntimeError("crash")

    monkeypatch.setattr(run_matrix, "run_condition_results", crash)
    with pytest.raises(RuntimeError, match="crash"):
        run_matrix.run_cell(make_cell(arms=["wrong"]), MODEL, smoke=True, dry_run=False)
    assert pool.exists()


def test_a_dry_run_keeps_pools():
    pool = make_pool(wrong_arm_params())
    run_matrix.run_cell(make_cell(arms=["wrong"]), MODEL, smoke=False, dry_run=True)
    assert pool.exists()


def test_dry_run_runs_nothing(monkeypatch):
    monkeypatch.setattr(run_matrix, "run_condition_results", lambda *_args: pytest.fail("ran a condition"))
    assert run_matrix.run_cell(make_cell(), MODEL, smoke=False, dry_run=True) == ["cell / wrong@text"]


@pytest.mark.parametrize("overrides, text_budget", [({"content_matched": True}, 512), ({}, 256)])
def test_only_content_matched_cells_use_the_cache_settings_for_text(monkeypatch, overrides, text_budget):
    write_frozen(text=dict(SETTINGS, max_new_tokens=256), cache=dict(SETTINGS, max_new_tokens=512))
    used = {}

    def fake_run(params, ids, seed):
        used[params["relay"]] = params["max_new_tokens"]
        return [result(1) for _ in ids]

    monkeypatch.setattr(run_matrix, "run_condition_results", fake_run)
    run_matrix.run_cell(make_cell(arms=["real", "real@text"], overrides=overrides), MODEL, smoke=False, dry_run=False)
    assert used == {"cache": 512, "text": text_budget}


def test_settings_relay():
    assert run_matrix.settings_relay({"overrides": {"content_matched": True}}, "text") == "cache"
    assert run_matrix.settings_relay({}, "text") == "text"


def test_the_printed_tuning_commands_have_no_trial_count(capsys):
    matrix = run_matrix.load_matrix(os.path.join(ROOT, "configs", "matrix.yaml"))
    run_matrix.print_tuning(matrix, "A")
    printed = capsys.readouterr().out
    assert "--mode full" in printed and "--trials" not in printed


def test_the_grid_files_hold_the_decided_values():
    c1 = run_matrix.load_matrix(os.path.join(ROOT, "configs", "grids", "c1_dose_qwen25.yaml"))
    c2 = run_matrix.load_matrix(os.path.join(ROOT, "configs", "grids", "c2_need_qwen25.yaml"))
    assert c1["seeds"] == c2["seeds"] == [0]
    assert c2["grid"]["hidden_gold"] == [0, 1, 2, "all_passages"]


def test_a_sweep_runs_what_it_can_then_reports_what_it_could_not(monkeypatch):
    def block_masking(params):
        return "blocked for this test" if params["mask_damaged"] and params["frac_zeroed"] else None

    monkeypatch.setattr(sweep_grid, "unsupported_reason", block_masking)
    write_frozen(SETTINGS, SETTINGS)
    pool = make_pool(dict(wrong_arm_params(), **SETTINGS))
    grid_file = os.path.join(ROOT, "configs", "grids", "c1_dose_qwen25.yaml")
    monkeypatch.setattr(sys, "argv", ["sweep_grid.py", grid_file, "--smoke"])
    monkeypatch.setattr(sweep_grid, "run_condition", lambda _params, ids, _seed: [1, 0, None, 1, 1])
    with pytest.raises(SystemExit, match="4 combinations"):
        sweep_grid.main()
    rows = hp_common.load_rows("results/grids/c1_dose_qwen25.smoke.jsonl")
    assert not pool.exists()
    assert len(rows) == 6   # frac_zeroed 0 (masked or not), and 4 unmasked levels
    assert all((row["n"], row["n_not_scored"], row["accuracy"]) == (4, 1, 0.75) for row in rows)


def full_study():
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    return optuna.create_study(direction="maximize", sampler=search_optuna.make_sampler("full", 0),
                               pruner=search_optuna.make_pruner("full"))


def completed(study):
    return [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]


def test_full_mode_runs_all_14_combos_on_the_whole_dev_split_without_few_shot(monkeypatch):
    seen = []

    def fake_run(params, ids, _seed):
        seen.append((params["prompt_template"], params["max_new_tokens"], params["few_shot"], len(ids)))
        return [0] * len(ids)   # always bad: a pruner would stop these early

    monkeypatch.setattr(search_optuna, "run_condition", fake_run)
    study = full_study()
    search_optuna.run_full_grid(study, search_optuna.make_objective({"arm": "real"}, "full", None, list(range(100)), 0))
    assert len(completed(study)) == len(study.trials) == 14
    expected = [(template, tokens, 0, 25) for template in ("v2_neutral_b", "v2_neutral_c")
                for tokens in (128, 192, 256, 320, 384, 448, 512)]
    assert sorted(seen) == sorted(expected * 4)   # 4 chunks of 25 questions each


def test_a_combo_that_crashed_is_run_again_before_anything_is_frozen():
    study = full_study()
    crashes = [True]

    def objective(trial):
        settings = search_optuna.suggest_full(trial)
        if crashes and len(study.trials) == 3:
            crashes.clear()
            raise RuntimeError("crash")
        return settings["max_new_tokens"]

    with pytest.raises(RuntimeError, match="crash"):
        search_optuna.run_full_grid(study, objective)
    assert len(search_optuna.unfinished_combos(study)) == 12

    search_optuna.run_full_grid(study, objective)
    assert search_optuna.unfinished_combos(study) == []
    assert len(completed(study)) == 14


def test_a_finished_full_grid_is_not_run_again():
    study = full_study()
    search_optuna.run_full_grid(study, lambda trial: search_optuna.suggest_full(trial)["max_new_tokens"])
    search_optuna.run_full_grid(study, lambda trial: pytest.fail("ran again"))
    assert len(study.trials) == 14


def test_light_mode_keeps_its_grid_and_its_pruner():
    assert isinstance(search_optuna.make_pruner("light"), optuna.pruners.MedianPruner)
    assert isinstance(search_optuna.make_pruner("full"), optuna.pruners.NopPruner)
    study = optuna.create_study(sampler=search_optuna.make_sampler("light", 0))
    study.optimize(lambda trial: search_optuna.suggest_light(trial, SETTINGS)["max_new_tokens"], n_trials=3)
    assert sorted(trial.params["max_new_tokens"] for trial in study.trials) == [256, 384, 512]


class FakeTrial:
    def suggest_categorical(self, _name, choices):
        return choices[0]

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
        hp_common.append_row(folder + "real.jsonl", saved_row(qid, real))
        hp_common.append_row(folder + "wrong.jsonl", saved_row(qid, wrong))
        hp_common.append_row(folder + "zeroed.jsonl", saved_row(qid, None))
    plot_results.summarize_matrix("cell", smoke=False)
    lines = capsys.readouterr().out.splitlines()
    wrong_line = [line for line in lines if line.startswith("wrong ")][0].split()
    assert wrong_line[1] == "2"                  # scored questions
    assert wrong_line[-3:-1] == ["1", "0"]       # discordant counts b and c
    assert any(line.startswith("zeroed") and "no scored questions" in line for line in lines)


def test_limit_hits_count_as_wrong_or_are_excluded():
    rows = [saved_row(0, 1), saved_row(1, 1, hits=(False, True, False)), saved_row(2, 0), saved_row(3, None)]
    assert plot_results.scores_by_question(rows, "wrong") == {0: 1, 1: 0, 2: 0}
    assert plot_results.scores_by_question(rows, "excluded") == {0: 1, 2: 0}
    with pytest.raises(ValueError, match="limit_hits"):
        plot_results.scores_by_question(rows, "ignored")


def test_a_hit_by_any_agent_counts_and_missing_flags_are_an_error():
    assert [plot_results.hit_any_limit(saved_row(0, 1, hits)) for hits in
            [(False, False, False), (True, False, False), (False, False, True)]] == [False, True, True]
    with pytest.raises(KeyError):
        plot_results.hit_any_limit({"qid": 0, "correct": 1})


def test_the_matrix_summary_reports_both_ways_with_discordant_counts(capsys):
    folder = "results/matrix/cell/"
    cut_off = (False, False, True)
    for row in [saved_row(0, 1), saved_row(1, 1, cut_off), saved_row(2, 1)]:
        hp_common.append_row(folder + "real.jsonl", row)
    for row in [saved_row(0, 0), saved_row(1, 1), saved_row(2, 1, cut_off)]:
        hp_common.append_row(folder + "none.jsonl", row)
    plot_results.summarize_matrix("cell", smoke=False)
    hits, rest = capsys.readouterr().out.split("limit hits counted as wrong:")
    as_wrong, excluded = rest.split("limit hits excluded:")
    assert hits.split()[-4:] == ["none", "1", "real", "1"]

    def none_line(text):
        return [line.split() for line in text.splitlines() if line.startswith("none")][0]

    # As wrong: real 1,0,1 and none 0,1,0. Excluded: only question 0 is in both arms.
    assert none_line(as_wrong)[1:3] == ["3", "33.3"] and none_line(as_wrong)[-3:-1] == ["2", "1"]
    assert none_line(excluded)[1:3] == ["2", "50.0"] and none_line(excluded)[-3:-1] == ["1", "0"]


def test_the_grid_plot_accepts_rows_with_none(tmp_path):
    hp_common.append_row("grid.jsonl", {"params": {"x": 1, "series": "a"}, "correct": [1, None, 0]})
    plot_results.plot_grid("grid.jsonl", "x", "series", "grid.png")
    assert (tmp_path / "grid.png").exists()
