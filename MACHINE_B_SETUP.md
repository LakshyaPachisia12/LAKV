# Machine B setup

Qwen3-4B moved to machine A on 2026-12-01 (its light tuning inherits from Qwen2.5). Machine B runs the cells of Mistral-7B-Instruct-v0.3 and Qwen3-8B (`configs/matrix.yaml`, `machine: B`).
It is not connected to machine A. Everything below is done on machine B, by you. The kit was written but **not run**
(2026-12-01): the PowerShell file was only parsed, never executed.

## One command

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_machine_b.ps1
```

Options: `-DryRun` (print every command, run none of the heavy ones), `-SkipA1`, `-SkipSmoke`, `-TargetDir`, `-Branch`,
`-MinFreeGB` (default 80), `-A1Questions` (default 50).

Each step prints `PASS`, `FAIL` or `SKIP`, and a summary at the end. The script exits 1 if any step failed. A failed setup
step skips everything after it. A model that did not download skips its A1 gate and its smoke run.

## The steps

| # | Step | What it does | Notes |
|---|---|---|---|
| 1 | free disk | needs `-MinFreeGB` (80) GB free on the clone's drive | The two models are about 31 GB in bf16 (Mistral 14.5, Qwen3-8B 16.5, from the usual file sizes, **not measured**). The venv is about 8 GB. Donor pools are deleted after each cell and are small by default (`on_demand`). With `LAKV_DONOR_POOL=stored` a Qwen3-8B pool was estimated at 27 GB (`logs/GPU_QUEUE.md`). |
| 2 | clone | `git clone`, or `git fetch` if it is already there | |
| 3 | checkout | `git checkout exp/matrix-runner`, then `git pull --ff-only` | Before the requirements, because `requirements.txt` differs per branch. |
| 4 | venv | `python -m venv .venv` | Use the same Python minor version as machine A. |
| 5 | requirements | `torch==2.11.0` from the cu128 index, then `requirements.txt` | The pins are those recorded in `requirements.txt`. Check that the driver supports CUDA 12.8. |
| 6 | CUDA | torch must see a GPU. Prints the GPU name and memory | **Write the name down**: `MACHINE_SPEED["B"]` in `scripts/estimate_hours.py` is still 1.0, a guess. |
| 7 | HF login | `whoami` against the Hub | Run `hf auth login` first. **Mistral-7B-Instruct-v0.3 is gated**: accept its licence on its model page with the same account. Not checked by the script. |
| 8 | download | `snapshot_download` of each model, skipping `consolidated*` and other duplicate weight files, then loads its config and tokenizer | The skip pattern comes from the Mistral repository layout as remembered. If a download is missing a file the load check fails. |
| 9 | A1 gate | `scripts/a1_cache_equals_text_v2.py --dtype bfloat16 --n 50` per model, then reads its `summary.json` | See below. |
| 10 | smoke | `scripts/run_matrix.py --machine B --smoke --cell <cell>` for `chain_mistral_hotpot`, `chain_qwen3_8b_hotpot`, then checks every arm has 5 rows | Default settings (no frozen settings exist yet). The wrong arm first builds 100 donor chains, about 15 minutes per model on the 4090. |

## Reading the A1 result

PASS means the gate verdict passed: no continuity problems, no length mismatches, mean KL and decisive top-1 agreement
within the frozen thresholds (`docs/PROTOCOL_V2.md`, section 4). Answer agreement is printed next to it and does **not**
decide PASS or FAIL. If it is below the pre-registered 0.95, add a section to `logs/ARM_PARITY.md` like section 8 (the
Qwen2.5 bf16 case) and report it as a failed criterion. Do not change the threshold.

Machine B must pass A1 for a model before any of that model's cells count (`configs/matrix.yaml`).

## After the script

1. Put the GPU name in the `machines:` line of `configs/matrix.yaml`, and set `MACHINE_SPEED["B"]` in
   `scripts/estimate_hours.py` from the smoke timings, then run `python scripts/estimate_hours.py --write`.
2. Read the smoke timings in the output and compare with `python scripts/estimate_hours.py`.
3. Tune: `python scripts/run_matrix.py --machine B --print_tuning`, then the printed commands (`RUNBOOK.md`, steps 4 to 6).

## Not verified

- The script has not been run, on any machine. Only its syntax was parsed.
- Model sizes, the cu128 driver requirement and the Mistral file layout are from memory.
- The default Python on machine B may not be the version the pins need.
