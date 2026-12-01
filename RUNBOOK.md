# RUNBOOK: hyperparameter search + experiment matrix

Two separate GPU machines (A = college 4090, B = new system) run in parallel.
They are not connected. Each one clones the repo, runs its own cells, and
pushes its own results. Results folders are per cell, so merging never conflicts.

## Files

```
search/hp_common.py      dev/test split, run_condition() (STUB - wire to harness), logging
search/search_optuna.py  tuning (Optuna TPE full, or light grid) -> configs/frozen/<model>.json
search/sweep_grid.py     grid sweeps for the curves (configs/grids/*.yaml)
search/plot_results.py   grid plots, Optuna plots, quick matrix summary with McNemar
scripts/run_matrix.py    runs the matrix for one machine, resumable, with ETA
configs/matrix.yaml      models, machines, tuning jobs, cells, tiers, est hours
configs/grids/           C1 dose curve, C2 graded need
tests/test_search.py     split, control-arm block, McNemar checks
```

## Run order (each machine does this on its own)

1. **Wire** `run_condition()` in `search/hp_common.py` to the harness, with protocol v2 switches ON. (Claude Code does this once, and it's committed for both machines.)
2. **Gate on this machine:** run the A1 cache = text test for this machine's models. Machine B must pass it before any B cell counts.
3. **Smoke:** `python scripts/run_matrix.py --machine A --smoke` (n=5 per arm, default settings). Fix any model that crashes. Write the measured seconds per question back into `est_hours`.
4. **Tune:** `python scripts/run_matrix.py --machine A --print_tuning`, then run the printed commands in order (core model first). Plots: `python search/plot_results.py optuna --study <name>`.
5. **Freeze:** commit `configs/frozen/*.json` and the `search/studies/*_trials.csv`. Don't retune after this.
6. **Run:** `python scripts/run_matrix.py --machine A --tier 1`, then `--tier 2`, then `--tier 3`. Resumable. If it crashes, rerun the same command.
7. **Grids** (machine A): `python search/sweep_grid.py configs/grids/c1_dose_qwen25.yaml`, same for c2.
8. **Check a cell:** `python search/plot_results.py matrix --cell chain_qwen25_hotpot`.
9. **Push** results from each machine on its own branch (`exp/matrix-A`, `exp/matrix-B`).

## Rules (also in CLAUDE.md)

- Tune only the real arm, on dev only. Control arms (none, wrong, zeroed, random) are blocked in code.
- Text relay and cache relay get the same number of trials. Report all trials.
- A model stays on one machine. Never compare arms run on different machines.
- A real run refuses to start without frozen settings. Only --smoke and --dry_run use defaults.
- The stub numbers are fake. Never quote them.

## To verify before tuning

- POOL_SIZE values in hp_common.py match the real loaders.
- The old n=300 runs used the first 300 questions in loader order (that's the test split here).
- The three template names (v2_neutral_a/b/c) map to real templates that are true in every arm.
- B5 arm names in matrix.yaml match what the fan-in code supports.
- The long-context dataset is chosen (QuALITY or Qasper) and fits in memory.
