# RUNBOOK: hyperparameter search + experiment matrix

Two separate GPU machines (A = college 4090, B = new system) run in parallel.
They are not connected. Each one clones the repo, runs its own cells, and
pushes its own results. Results folders are per cell, so merging never conflicts.

## Files

```
search/hp_common.py      dev/test split, run_condition(), logging
search/search_optuna.py  tuning (full or light grid, Optuna GridSampler) -> configs/frozen/<model>.json
search/sweep_grid.py     grid sweeps for the curves (configs/grids/*.yaml)
search/plot_results.py   grid plots, Optuna plots, quick matrix summary with McNemar
scripts/run_matrix.py    runs the matrix for one machine, resumable, with ETA
configs/matrix.yaml      models, machines, tuning jobs, cells, tiers, est hours
configs/grids/           C1 dose curve, C2 graded need
tests/test_search.py     split, control-arm block, McNemar checks
harness/condition_plan.py    params -> harness config, or NotImplementedError (no model needed)
harness/condition_runner.py  runs a config on the real pipelines and logs every question
```

## Run order (each machine does this on its own)

1. **Wire** (done): `run_condition()` runs the real pipelines with protocol v2 on. Before a run, check what is blocked: `python scripts/run_matrix.py --machine A --dry_run`.
2. **Gate on this machine:** run the A1 cache = text test for this machine's models. Machine B must pass it before any B cell counts.
3. **Smoke:** `python scripts/run_matrix.py --machine A --smoke` (n=5 per arm, default settings). Fix any model that crashes. Write the measured seconds per question back into `est_hours`.
4. **Tune:** `python scripts/run_matrix.py --machine A --print_tuning`, then run the printed commands in order (core model first). Plots: `python search/plot_results.py optuna --study <name>`.
5. **Freeze:** (`.gitignore` allows these CSVs) commit `configs/frozen/*.json` and the `search/studies/*_trials.csv`. Don't retune after this.
6. **Run:** `python scripts/run_matrix.py --machine A --tier 1`, then `--tier 2`, then `--tier 3`. Resumable. If it crashes, rerun the same command.
7. **Grids** (machine A): `python search/sweep_grid.py configs/grids/c1_dose_qwen25.yaml`, same for c2.
8. **Check a cell:** `python search/plot_results.py matrix --cell chain_qwen25_hotpot`.
9. **Push** results from each machine on its own branch (`exp/matrix-A`, `exp/matrix-B`). Git ignores `results/`, so add only the result files: `git add -f results/matrix results/grids`, plus `git add logs/run_condition`. Never add `results/matrix_pools` (donor caches, many GB).

## Rules (also in CLAUDE.md)

- Tune only the real arm, on dev only. Control arms (none, wrong, zeroed, random) are blocked in code.
- Text relay and cache relay get the same number of trials. Report all trials.
- A model stays on one machine. Never compare arms run on different machines.
- A real run refuses to start without frozen settings. Only --smoke and --dry_run use defaults.
- The old stub numbers are fake. Never quote them.
- A score of `null` means the question could not be scored (no donor within 5%, or out of memory). It is not a wrong answer. The log has the reason.
- `hit_limit_agent0/1/2` says whether that agent used its whole token budget without finishing. The matrix summary reports accuracy two ways: limit hits counted as wrong, and limit hits excluded.

## How the settings map to the harness

- The receivers see no passages (`_nopass`, the same as `hidden_gold: all_passages`). `hidden_gold: 0` shows them all 10.
- `max_new_tokens` is the budget of **every** agent, not only the last one.
- Templates: `v2_neutral_b` and `_c` are `--d4_wording` `b1` and `b1_explicit`. `v2_neutral_a` was dropped because
  it is misleading in the wrong arms.
- Full tuning runs all 14 combinations (2 templates x `max_new_tokens` 128 to 512 in steps of 64) on the whole dev
  split, with no pruning. If it crashes, rerun the same command: unfinished combinations run again before anything
  is frozen. `few_shot` is fixed at 0.
- `frac_zeroed` zeroes the **last** part of the cache at every hop (operator `fill`).
- `seed` sets the donor draw, the random arm's noise and which gold passage is hidden. Decoding is greedy, so it does
  not change the real arm otherwise.
- The wrong arm's donors are always questions 300 to 399. The old n=100 runs used 100 to 199.
- Each wrong-arm setup first runs 100 donor chains, even in a smoke run. By default only their token ids are saved,
  and each donor cache is rebuilt when it is needed by repeating its original forward calls, then freed. This costs
  extra GPU time for each wrong-arm question. Every rebuild is checked against the original cache's checksum: look
  for `checksum_matches` in `donor_rebuilds` in the logs.
- `LAKV_DONOR_POOL=stored` keeps the caches on disk instead (sizes: `logs/POOL_DISK_OPTIONS.md`, option 1).
  `LAKV_POOL_DIR` moves pools to another drive.
- A cell's or grid's pools are deleted when it finishes. If it crashes, they are kept for the rerun. A later cell
  with the same settings runs the donor chains again.
- A content-matched (B1) cell uses the model's **cache** frozen settings for all four arms. Its real cache arm must
  run before its wrong arms (this is checked).
- Grids use seed 0 only, because decoding is greedy.

## Fan-in under protocol v2 (B5)

- Code: `lakv/recursive_pipeline.py` (switches in `RecursivePipelineConfig.switches`), `harness/fanin_arms.py` (arm table),
  `harness/fanin_runner.py` (run, log, donor pool). The three agents are child 0, child 1 and the aggregator, so
  `hit_limit_agent0/1/2` are in that order. The aggregator sees no passages.
- All v2 switches are on: D3 (each child's cache ends with its stop token; the aggregator prompt has no second BOS after a
  cache), D1 (every decode is primed, penalty over the current turn only), D4 (one aggregator prompt that is true in every
  arm, `NEUTRAL_AGGREGATOR_PROMPTS`), D7 (the text arm gets the same decode and the stop token as text), D11 (seeded noise).
- `max_new_tokens` is the budget of both children and the aggregator. Donors are the questions 300 to 399, rebuilt on demand.
- Arms: `none` and `aggregator_only` are the same arm (every child dropped); `wrong` and `length_matched` are the same arm
  (every child replaced by a donor within 5%). `one_child_wrong` and `one_child_none` change the **last** child unless the
  params give `replaced_child` (0 or 1); matrix.yaml has one entry for each, so child 0 needs a second entry.
- Not done: the filler child cache of B5_DESIGN.md (an "empty" child that keeps the length), merge orders other than
  reversing, `n_children=4`, and the aggregator that sees all ten passages.

## Delegation under protocol v2

- Code: `lakv/rlm_repl_kv.py` (`prompt_wording`, `record_trace`, `fix_d11`), `harness/delegation_arms.py`,
  `harness/delegation_runner.py`. Arms: real, none (sub-call cache dropped), wrong, zeroed, random, and real as text.
- v2 switches here: no decision cue (D5), `llm_query` returns a placeholder in the kv channels (D10), seeded noise (D11), and the
  root prompt gets one neutral sentence, true in every arm (D4, `RLM_NEUTRAL_NOTES`). D1, D3 and D7 do not apply (the root
  decodes token by token with its own penalty, unchanged).
- `max_new_tokens` is the budget of every root turn and every sub-call; a session has at most 10 root turns.
- Each log row has `trace`: every token the root was given and generated, and every sub-call's prompt, in order.
  `agents` lists the root (first prompt) and each sub-call. `hit_limit_agent0` = the root ran out of turns or a root turn used
  its whole budget; `hit_limit_agent1` = a sub-call used its whole budget (None if there was no sub-call); agent 2 is always None.
- The wrong arm's donors are answer regions of questions 300 to 399, stored on disk (a few MB each, no on-demand rebuild).

## Thinking mode (Qwen3)

`thinking: true` in a cell's overrides: the relayed cache keeps the `<think>` block as generated, scoring reads only the text
after `</think>`, and a final answer with no `</think>` counts as wrong and as a limit hit (`think_unclosed` in the log). Full
rule: `docs/PROTOCOL_V2.md`, section 7. Thinking runs write to their own log and pool folders (`_think`).

## To settle before tuning

- Checked: POOL_SIZE for hotpotqa, 2wiki and gsm8k, and that the test split matches the old runs.
- Not implemented: see the NOT IMPLEMENTED lines of the dry run for each machine.
- Llama-3.1 runs in the chain only. It is a gated model: accept its licence and log in to Hugging Face first, then
  run A1 on it. The dry run cannot see either. Fan-in and delegation stop on scaled RoPE.
- The long-context dataset still has to be chosen. Its POOL_SIZE is a placeholder.
