"""Grid sweeps for the curves (C1 dose, C2 graded need, C7 hops).

A grid file (YAML) says what is fixed, what is swept, the seeds and the machine.
Generation settings come from the frozen tuning results, never from the grid.

Example:
  python search/sweep_grid.py configs/grids/c1_dose_qwen25.yaml
  python search/sweep_grid.py configs/grids/c1_dose_qwen25.yaml --smoke
"""
import argparse
import itertools
import os

import yaml

from hp_common import (append_row, delete_donor_pools, get_question_ids, load_frozen, load_rows,
                       params_key, run_condition, scored_only,
                       unsupported_reason)


def all_combinations(grid):
    names = list(grid.keys())
    combos = []
    for values in itertools.product(*[grid[name] for name in names]):
        combos.append(dict(zip(names, values)))
    return combos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("grid_file")
    parser.add_argument("--smoke", action="store_true", help="5 questions, 1 seed")
    args = parser.parse_args()

    with open(args.grid_file) as f:
        spec = yaml.safe_load(f)

    fixed = spec["fixed"]
    seeds = spec.get("seeds", [0])
    question_ids = get_question_ids(fixed["dataset"], spec.get("split", "test"))
    n = spec.get("n", len(question_ids))
    question_ids = question_ids[:n]
    if args.smoke:
        question_ids = question_ids[:5]
        seeds = seeds[:1]

    out = os.path.join("results", "grids", spec["name"] + (".smoke" if args.smoke else "") + ".jsonl")
    done = set()
    for row in load_rows(out):
        done.add(params_key(row["params"], row["split"], row["seed"]))

    combos = all_combinations(spec["grid"])
    total = len(combos) * len(seeds)
    count = 0
    blocked = []
    finished_params = []
    for swept in combos:
        params = dict(fixed)
        params.update(swept)
        relay = params.get("relay", "cache")
        params.update(load_frozen(params["model"], relay))
        params = {k: v for k, v in params.items() if not k.startswith("_")}

        reason = unsupported_reason(params)
        if reason:
            count += len(seeds)
            blocked.append(swept)
            print(f"[{count}/{total}] NOT IMPLEMENTED {swept}: {reason}")
            continue

        finished_params.append(params)
        for seed in seeds:
            count += 1
            key = params_key(params, spec.get("split", "test"), seed)
            if key in done:
                print(f"[{count}/{total}] skip (done): {swept} seed={seed}")
                continue
            correct = run_condition(params, question_ids, seed)
            scored = scored_only(correct)
            accuracy = sum(scored) / len(scored) if scored else None
            append_row(out, {"params": params, "split": spec.get("split", "test"),
                             "seed": seed, "question_ids": question_ids,
                             "correct": correct, "n": len(scored),
                             "n_not_scored": len(correct) - len(scored), "accuracy": accuracy})
            print(f"[{count}/{total}] {swept} seed={seed} acc={accuracy} "
                  f"({len(scored)}/{len(correct)} scored)")
    # Reached only when every combination above is done: a crash keeps the pools for the rerun.
    for params in finished_params:
        delete_donor_pools(params)
    print("results in", out)
    if blocked:
        raise SystemExit(f"{len(blocked)} combinations are NOT IMPLEMENTED and did not run (see above)")


if __name__ == "__main__":
    main()
