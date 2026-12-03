# Tuning Mistral-7B-Instruct-v0.3 and Qwen3-8B (written 2026-12-03, from reading the code; nothing was run)

Code read: `search/search_optuna.py`, `search/hp_common.py`, `scripts/run_matrix.py`, `RUNBOOK.md`, `configs/matrix.yaml`,
`harness/condition_plan.py`, `docs/PROTOCOL_V2.md` section 7, and the saved Qwen2.5 studies in `search/studies/`.

## What Qwen2.5 did (the recipe to repeat)

- Dataset HotpotQA, layout chain, the real arm only, the dev split (100 questions, `search/hp_common.py::get_question_ids`,
  seed 1234, never a test or donor question), seed 0, greedy.
- Mode `full`: all 14 combinations (2 templates `v2_neutral_b`, `v2_neutral_c` x 7 token budgets 128 to 512), each on all 100
  dev questions, no pruning. `few_shot` fixed at 0. Once for `--relay text`, once for `--relay cache`.
- Output: `search/studies/tune_<model>_hotpotqa_chain_<relay>_full.db` (resumable Optuna study) and `..._trials.csv` (written at the
  end), and `configs/frozen/<model>.json` with the keys `text` and `cache` (`save_frozen`, `search_optuna.py:127-142`). Each entry holds
  `prompt_template`, `max_new_tokens`, `few_shot`, `_study`, `_dev_accuracy`. An existing key is overwritten with a printed WARNING.
- The Qwen2.5 `text` entry was then edited by hand to the cache setting (see its `_note`). The code does not do that. Decide the same
  for the new models before you run cells: B1 cells and all control arms read only the `cache` entry.

## Commands (PowerShell, from the repo root of a clone that has the venv, on the GPU machine)

Hugging Face login first (`hf auth login`); Mistral-7B-Instruct-v0.3 is gated, accept its licence on the same account.
Do not run these in the matrix-runner folder while its queue is using the GPU.

```powershell
$py = "C:\Users\Student5\Projects\LAKV\.venv\Scripts\python.exe"

# Mistral, full grid: 14 combinations x 100 dev questions, text then cache
& $py search\search_optuna.py --model mistralai/Mistral-7B-Instruct-v0.3 --relay text  --mode full
& $py search\search_optuna.py --model mistralai/Mistral-7B-Instruct-v0.3 --relay cache --mode full

# Qwen3-8B, the same full grid (what you asked for). --dataset hotpotqa --layout chain --seed 0 are the defaults.
& $py search\search_optuna.py --model Qwen/Qwen3-8B --relay text  --mode full
& $py search\search_optuna.py --model Qwen/Qwen3-8B --relay cache --mode full
```

`configs/matrix.yaml` does NOT plan this for Qwen3-8B. It says `{model: qwen3_8b, mode: light, inherit: mistral}`, and
`python scripts\run_matrix.py --machine B --print_tuning` prints this instead (Mistral must be frozen first, else `load_inherited` fails):

```powershell
& $py search\search_optuna.py --model Qwen/Qwen3-8B --relay text  --mode light --inherit mistralai/Mistral-7B-Instruct-v0.3
& $py search\search_optuna.py --model Qwen/Qwen3-8B --relay cache --mode light --inherit mistralai/Mistral-7B-Instruct-v0.3
```

Light = Mistral's template, 3 token budgets (256, 384, 512), same 100 dev questions, pruner on. Pick one of the two for Qwen3-8B
and say which in the paper; running both writes to the same `configs/frozen/Qwen3-8B.json` and the second overwrites the first.
Both write to `search/studies/tune_Qwen3-8B_hotpotqa_chain_<relay>_<mode>.db` (the mode is in the name, so the studies do not mix).

If a run stops, run the same command again: the study resumes and unfinished combinations run first (`run_full_grid`).
After the four commands: commit `configs/frozen/*.json` and `search/studies/*_trials.csv` (RUNBOOK step 5). Do not retune after that.

## The Qwen3 thinking rule and tuning

- The rule (`docs/PROTOCOL_V2.md` section 7): with `thinking: true` the relayed cache and text keep the `<think>` block as generated,
  and scoring reads only the text after the last `</think>`; an answer without `</think>` is wrong and counts as a limit hit.
- `search_optuna.py` never sets `thinking` (its `base_params` hold model, dataset, layout, relay, arm), and `condition_plan.py:171`
  reads `params.get("thinking", False)`. So tuning runs in non-thinking mode: no think block exists, nothing is stripped before scoring.
  The rule does not apply to the tuning commands above.
- The two thinking cells (`chain_qwen3_8b_hotpot_think`, `chain_qwen3_8b_2wiki_think`) take the frozen `template` and `few_shot` and then
  override `max_new_tokens: 2048` (`run_matrix.py:152-154`: `params.update(settings)` then `params.update(overrides)`). The tuned token
  budget is therefore not used there. Only the template carries over. Tuning in thinking mode would need a new `--thinking` flag in
  `search_optuna.py` and would cost about 6x the decode time (`logs/GPU_QUEUE.md`, job 14). I did not add it.

## Hours on a 4090 (estimates)

Measured from the Qwen2.5 study databases (trial start and complete times, 2026-12-01): text 14 trials = 2.85 h (10 to 13 min each), cache
14 trials = 3.50 h (13 to 16 min each), total 6.35 h, about 7.5 to 8.5 s per dev question. `scripts/estimate_hours.py` scales by parameters
(Mistral 7.25 B, Qwen3-8B 8.2 B, Qwen2.5 7.6 B).

| job | arithmetic | GPU hours |
|---|---|---|
| Mistral full, text + cache | 6.35 x 7.25 / 7.6 | about 6.1 (matrix says 6.6) |
| Qwen3-8B full, text + cache | 6.35 x 8.2 / 7.6 | about 6.9 |
| Qwen3-8B light, text + cache | 6 trials x 0.227 h x 1.08 | about 1.5 (matrix says 1.6) |

Add model download and first load (Mistral about 14.5 GB, Qwen3-8B about 16.5 GB, sizes from memory, not measured) and an unknown speed
factor for the machine: `MACHINE_SPEED["B"]` is a guess of 1.0. These are scaled by parameter count, not measured on either model. Mistral
may answer longer or shorter than Qwen2.5, so trust them to about 25%.

## Which cells refuse to run without a frozen file

`scripts/run_matrix.py:120-136` and `search/hp_common.py:160-167`:

```python
def settings_for(model_name, relay, allow_default):
    try:
        settings = load_frozen(model_name, relay)
    except FileNotFoundError:
        if not allow_default:
            raise
        print(f"  WARNING: no frozen settings for {model_name}; using defaults (smoke/dry run only)")
        settings = DEFAULT_SETTINGS
...
        params.update(settings_for(model_name, settings_relay(cell, relay),
                                   allow_default=smoke or dry_run))
```

- A real run (no `--smoke`, no `--dry_run`) raises `FileNotFoundError` at the first arm of any cell whose model has no file.
  That is 16 cells: Llama (2), Mistral (6: chain hotpot, chain 2wiki, b1, fanin, longctx, deleg), Qwen3-4B (2), Qwen3-8B (6: chain hotpot,
  chain 2wiki, both think cells, b1, longctx). All Qwen2.5 cells have a file, including `b1_qwen25_2wiki`.
- Nothing silently uses defaults in a real run. Only `--smoke` and `--dry_run` do, and they print the WARNING line (defaults:
  `v2_neutral_b`, 512 tokens, no few-shot). Confirmed by `run_matrix.py --cell chain_mistral_hotpot --dry_run`, which printed the WARNING.
- One gap: only `FileNotFoundError` is caught. If a file exists but lacks the `text` or `cache` key, `load_frozen` raises `KeyError` mid-cell,
  after the earlier arms have already run. Freeze both relays before starting a model's cells.
