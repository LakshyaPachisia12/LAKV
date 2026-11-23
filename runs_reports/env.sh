# Runbook 1.2 shell setup, adapted: Windows paths, venv on PATH, UTF-8 mode. Source at start of every session.
export PYTHONUTF8=1 PYTHONUNBUFFERED=1
export PATH="/c/Users/Student5/Projects/LAKV/.venv/Scripts:$PATH"
export LAKV_BASE=/c/Users/Student5/Projects/LAKV_wt/base   # control tree (consolidate-v9); created only if a regression fallback is needed
export MD=/c/Users/Student5/Projects/LAKV_wt/matched-donor NC=/c/Users/Student5/Projects/LAKV_wt/relay-necessity-curve
export POOLS=/c/Users/Student5/Projects/LAKV_runs/pools
export OUT=/c/Users/Student5/Projects/LAKV_runs/sendback
export PROFILE=profiles/qwen_gsm8k.json
export COMMON="--model Qwen/Qwen2.5-7B-Instruct --dataset hotpotqa --profile_path $PROFILE"
export B0=results/run_20261009_113254/experiment_results.json
export B1=results/run_20261011_122408/experiment_results.json
latest() { ls -dt "$1"/run_* | head -1; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1   # added after user instruction: weights/dataset are cached, never download
