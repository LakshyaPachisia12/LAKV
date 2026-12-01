"""Tune generation settings with Optuna (grid search), then freeze them.

Two modes:
  full  - every combination of prompt template and max_new_tokens (14), each on
          the whole dev split, with no pruning.
          Use for the core models (Qwen2.5-7B, Mistral-7B).
  light - template inherited from a core model; only max_new_tokens is searched
          (small grid). Use for the other models.

few_shot is fixed at 0.

Fairness rules (enforced or required):
  - Only the REAL arm is tuned. Control arms are blocked by check_tunable().
  - Text relay and cache relay get the SAME number of trials.
  - Tuning uses the dev split only. Test is never touched here.
  - Every trial is saved to CSV. Report them all in the appendix.

Examples:
  python search/search_optuna.py --model Qwen/Qwen2.5-7B-Instruct --relay text
  python search/search_optuna.py --model Qwen/Qwen2.5-7B-Instruct --relay cache
  python search/search_optuna.py --model meta-llama/Llama-3.1-8B-Instruct --relay cache \
      --mode light --inherit Qwen/Qwen2.5-7B-Instruct
"""
import argparse
import itertools
import json
import os

import optuna

from hp_common import (check_tunable, frozen_path, get_question_ids,
                       run_condition)

CHUNK = 25  # report to the pruner every 25 questions

# Decided BEFORE seeing results. Copy this into the paper appendix.
# Every template must be true in every arm (protocol v2 rule).
TEMPLATES = ["v2_neutral_b", "v2_neutral_c"]
TOKEN_GRID_FULL = [128, 192, 256, 320, 384, 448, 512]
FULL_GRID = {"prompt_template": TEMPLATES, "max_new_tokens": TOKEN_GRID_FULL}
FEW_SHOT = 0  # fixed, not searched
TOKEN_GRID_LIGHT = [256, 384, 512]


def suggest_full(trial):
    return {
        "prompt_template": trial.suggest_categorical("prompt_template", TEMPLATES),
        "max_new_tokens": trial.suggest_categorical("max_new_tokens", TOKEN_GRID_FULL),
        "few_shot": FEW_SHOT,
    }


def suggest_light(trial, inherited):
    settings = dict(inherited)
    settings["max_new_tokens"] = trial.suggest_categorical("max_new_tokens", TOKEN_GRID_LIGHT)
    return settings


def make_objective(base_params, mode, inherited, dev_ids, seed):
    def objective(trial):
        if mode == "full":
            settings = suggest_full(trial)
        else:
            settings = suggest_light(trial, inherited)
        params = dict(base_params)
        params.update(settings)
        check_tunable(params)

        correct = []
        for start in range(0, len(dev_ids), CHUNK):
            chunk = dev_ids[start:start + CHUNK]
            scores = run_condition(params, chunk, seed)
            if None in scores:
                # Leaving it out would give each trial different questions.
                raise RuntimeError("a question could not be scored (see logs/run_condition), "
                                   "so this trial cannot be compared with the others")
            correct += scores
            trial.report(sum(correct) / len(correct), step=len(correct))
            if trial.should_prune():
                raise optuna.TrialPruned()
        return sum(correct) / len(correct)
    return objective


def make_sampler(mode, seed):
    grid = FULL_GRID if mode == "full" else {"max_new_tokens": TOKEN_GRID_LIGHT}
    return optuna.samplers.GridSampler(grid, seed=seed)


def make_pruner(mode):
    """Full mode never prunes, so every combination gets the whole dev split."""
    if mode == "full":
        return optuna.pruners.NopPruner()
    return optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=CHUNK)


def unfinished_combos(study):
    """The combinations of the full grid that no trial has completed."""
    done = [trial.params for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    combos = []
    for template, tokens in itertools.product(TEMPLATES, TOKEN_GRID_FULL):
        combo = {"prompt_template": template, "max_new_tokens": tokens}
        if combo not in done:
            combos.append(combo)
    return combos


def run_full_grid(study, objective):
    """Complete all combinations, also after a crash.

    GridSampler counts a crashed trial as done and would never repeat it. So
    anything still unfinished is queued again by hand, one at a time."""
    if not study.sampler.is_exhausted(study):
        study.optimize(objective, n_trials=len(TEMPLATES) * len(TOKEN_GRID_FULL))
    for combo in unfinished_combos(study):
        study.enqueue_trial(combo)
        study.optimize(objective, n_trials=1)
    if unfinished_combos(study):
        raise RuntimeError(f"not every combination finished: {unfinished_combos(study)}")


def load_inherited(model, relay):
    with open(frozen_path(model)) as f:
        return json.load(f)[relay]


def save_frozen(model, relay, settings, study_name, dev_value):
    path = frozen_path(model)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frozen = {}
    if os.path.exists(path):
        with open(path) as f:
            frozen = json.load(f)
    if relay in frozen:
        print(f"WARNING: overwriting frozen '{relay}' settings in {path}")
    entry = dict(settings)
    entry["_study"] = study_name
    entry["_dev_accuracy"] = dev_value
    frozen[relay] = entry
    with open(path, "w") as f:
        json.dump(frozen, f, indent=2)
    print("frozen settings written to", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--relay", required=True, choices=["text", "cache"])
    parser.add_argument("--dataset", default="hotpotqa")
    parser.add_argument("--layout", default="chain")
    parser.add_argument("--mode", default="full", choices=["full", "light"])
    parser.add_argument("--inherit", default=None, help="core model to inherit from (light mode)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    inherited = None
    if args.mode == "light":
        if args.inherit is None:
            raise SystemExit("--mode light needs --inherit <core model>")
        inherited = load_inherited(args.inherit, args.relay)
        inherited = {k: v for k, v in inherited.items() if not k.startswith("_")}

    short = args.model.split("/")[-1]
    name = f"tune_{short}_{args.dataset}_{args.layout}_{args.relay}_{args.mode}"
    os.makedirs("search/studies", exist_ok=True)

    study = optuna.create_study(
        study_name=name,
        storage=f"sqlite:///search/studies/{name}.db",
        load_if_exists=True,
        direction="maximize",
        sampler=make_sampler(args.mode, args.seed),
        pruner=make_pruner(args.mode),
    )

    base_params = {"model": args.model, "dataset": args.dataset, "layout": args.layout,
                   "relay": args.relay, "arm": "real"}
    dev_ids = get_question_ids(args.dataset, "dev")
    objective = make_objective(base_params, args.mode, inherited, dev_ids, args.seed)
    if args.mode == "full":
        run_full_grid(study, objective)
    else:
        study.optimize(objective, n_trials=len(TOKEN_GRID_LIGHT))

    study.trials_dataframe().to_csv(f"search/studies/{name}_trials.csv", index=False)
    print("best dev accuracy:", round(study.best_value, 3))
    print("best params:", study.best_params)

    if args.mode == "full":
        best = suggest_full(optuna.trial.FixedTrial(study.best_params))
    else:
        best = suggest_light(optuna.trial.FixedTrial(study.best_params), inherited)
    save_frozen(args.model, args.relay, best, name, study.best_value)


if __name__ == "__main__":
    main()
