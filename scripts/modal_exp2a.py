"""Experiment 2 part A on Modal (RESULTS_LOG R-110): the attention-mass and logit audit of scripts/attention_mass.py for the three
models that the local 4090 queue did not cover, so the table has the same six models as the zero-key accuracy table. Nothing
here is a result.

  OLMo-2-1124-7B-Instruct and Llama-3.1-8B-Instruct   -> L40S (48 GB)
  Qwen2.5-14B-Instruct                                -> A100-80GB (the 14B model is about 30 GB in bf16, plus eager attention weights)

Per model two runs, exactly as scripts/run_exp2a.ps1 does locally (HotpotQA questions 0-19, last 10% of the sender cache):
    attention_mass.py --condition intact --pct 10 --n 20 --logits     and     --condition zeroed --pct 10 --n 20
Results land on the volume in /exp2a_out (a smoke in /exp2a_out_smoke); a model whose two summaries already exist is skipped.

Run (from the repo root; scripts/launch_modal_exp2a.ps1 does smoke, then the full run detached):
    modal run scripts/modal_exp2a.py --models olmo2,llama31 --smoke        2 questions, in /exp2a_out_smoke
    modal run --detach scripts/modal_exp2a.py --models olmo2,llama31       L40S
    modal run --detach scripts/modal_exp2a.py --models qwen25_14b          A100-80GB
Models of different GPU types cannot go in one call: launch one window per GPU type.
    modal volume get lakv-vol /exp2a_out <new local folder>                download the summaries
    python scripts/analyze_exp2a.py --dir <local folder> --json results/exp2a_summary6.json
"""

import json
import math
import os
import subprocess
import sys
import threading
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
REMOTE_ROOT = "/root/lakv"
VOLUME_NAME = "lakv-vol"
SECRET_NAME = "huggingface-secret"      # the same secret modal_runner.py uses
MOUNT = "/vol"
OUT_DIR = f"{MOUNT}/exp2a_out"
SMOKE_OUT_DIR = f"{MOUNT}/exp2a_out_smoke"
N_QUESTIONS = 20
SMOKE_N = 2
PCT = 10
COMMIT_EVERY_S = 300
CODE_DIRS = ("lakv", "lakv_v2", "harness", "search", "scripts", "configs", "profiles")   # as modal_runner.py
CODE_FILES = ("run.py",)

MODELS = {"olmo2": "allenai/OLMo-2-1124-7B-Instruct", "llama31": "meta-llama/Llama-3.1-8B-Instruct",
          "qwen25_14b": "Qwen/Qwen2.5-14B-Instruct"}
QK_NORM_MODELS = {"olmo2"}   # a QK-normed key has a bounded logit, so a zero key can capture LESS than the real key (R-024: 0.84x)
GPU_FOR_MODEL = {"olmo2": "L40S", "llama31": "L40S", "qwen25_14b": "A100-80GB"}

image = (
    modal.Image.debian_slim(python_version="3.12")
    # the versions pinned in requirements.txt and used by modal_runner.py
    .pip_install("torch==2.11.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==5.16.1", "datasets==5.0.1", "accelerate==1.14.0", "huggingface_hub==1.31.0",
                 "numpy", "scipy", "matplotlib", "pyyaml", "optuna", "tqdm")
    .env({"HF_HOME": f"{MOUNT}/hf", "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONUNBUFFERED": "1"})
)
if modal.is_local():
    for folder in CODE_DIRS:
        image = image.add_local_dir(str(ROOT / folder), f"{REMOTE_ROOT}/{folder}", ignore=["**/__pycache__", "**/*.pyc"])
    for name in CODE_FILES:
        image = image.add_local_file(str(ROOT / name), f"{REMOTE_ROOT}/{name}")

app = modal.App("lakv-exp2a", image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)   # the existing volume; never create a new one here
COMMON = dict(volumes={MOUNT: volume}, secrets=[modal.Secret.from_name(SECRET_NAME, required_keys=["HF_TOKEN"])],
              timeout=8 * 60 * 60, cpu=4)


def summary_path(out_dir: str, model_key: str, condition: str) -> str:
    """Where attention_mass.py writes a run's summary (output_stem + .summary.json). Pure."""
    stem = f"{MODELS[model_key].split('/')[-1]}_hotpotqa_{condition}{PCT}" + ("_logits" if condition == "intact" else "")
    return f"{out_dir}/{stem}.summary.json"


def build_commands(model_keys: list, smoke: bool) -> list:
    """[(summary path, argv)] for the runs of one call (argv relative to REMOTE_ROOT). Pure, so it is testable."""
    if not model_keys:
        raise SystemExit("--models is empty")
    unknown = [m for m in model_keys if m not in MODELS]
    if unknown:
        raise SystemExit(f"unknown model(s) {unknown}; choose from {sorted(MODELS)}")
    gpus = {GPU_FOR_MODEL[m] for m in model_keys}
    if len(gpus) > 1:
        raise SystemExit(f"{model_keys} need different GPUs ({sorted(gpus)}): launch one call per GPU type")
    out_dir, n = (SMOKE_OUT_DIR, SMOKE_N) if smoke else (OUT_DIR, N_QUESTIONS)
    commands = []
    for key in model_keys:
        base = ["python", "scripts/attention_mass.py", "--model", MODELS[key], "--dataset", "hotpotqa", "--pct", str(PCT),
                "--n", str(n), "--output_dir", out_dir]
        commands.append((summary_path(out_dir, key, "intact"), base + ["--condition", "intact", "--logits"]))
        commands.append((summary_path(out_dir, key, "zeroed"), base + ["--condition", "zeroed"]))
    return commands


def check_summaries(out_dir: str, model_keys: list, n: int) -> list:
    """Mechanical checks on what a run wrote (problems as strings; empty = pass): both summaries exist, n_questions is n, the
    layer-wise lists have one entry per layer and are finite, the mass is a share (0 to 1) and, except for QK-norm models (where lower is the predicted direction), zeroing does not lower it."""
    problems = []
    for key in model_keys:
        loaded = {}
        for condition in ("intact", "zeroed"):
            path = Path(summary_path(out_dir, key, condition))
            if not path.exists():
                problems.append(f"{key}: {path.name} is missing")
                continue
            loaded[condition] = json.loads(path.read_text(encoding="utf-8"))
        for condition, summary in loaded.items():
            if summary.get("n_questions") != n:
                problems.append(f"{key}/{condition}: n_questions {summary.get('n_questions')}, want {n}")
            per_layer = summary.get("mass_damaged_per_layer") or []
            if not per_layer or any(not math.isfinite(v) or not 0 <= v <= 1 for v in per_layer):
                problems.append(f"{key}/{condition}: mass_damaged_per_layer is empty or outside [0, 1]")
        if "intact" in loaded and "frac_below_zero_kept_per_layer" not in loaded["intact"]:
            problems.append(f"{key}/intact: no logit distribution (was --logits passed?)")
        if (key not in QK_NORM_MODELS and len(loaded) == 2
                and loaded["zeroed"]["mass_damaged_mean"] < loaded["intact"]["mass_damaged_mean"]):
            problems.append(f"{key}: zeroed mass {loaded['zeroed']['mass_damaged_mean']:.4f} is below intact "
                            f"{loaded['intact']['mass_damaged_mean']:.4f}")
    return problems


def run_remote(model_keys: list, smoke: bool) -> list:
    """Inside the container: run the commands from REMOTE_ROOT, committing the Volume as it goes. Returns the problems."""
    os.chdir(REMOTE_ROOT)
    subprocess.run(["nvidia-smi"], check=False)
    stop = threading.Event()

    def commit_regularly():
        while not stop.wait(COMMIT_EVERY_S):
            volume.commit()

    threading.Thread(target=commit_regularly, daemon=True).start()
    problems = []
    try:
        for summary, command in build_commands(model_keys, smoke):
            if Path(summary).exists():
                print(f"skip (exists): {summary}", flush=True)
                continue
            print("RUN", " ".join(command), flush=True)
            code = subprocess.run([sys.executable, *command[1:]]).returncode
            volume.commit()
            if code != 0:
                problems.append(f"exit code {code}: {' '.join(command[2:6])} {command[command.index('--condition') + 1]}")
        problems += check_summaries(SMOKE_OUT_DIR if smoke else OUT_DIR, model_keys, SMOKE_N if smoke else N_QUESTIONS)
    finally:
        stop.set()
        volume.commit()
    return problems


@app.function(gpu="L40S", memory=48 * 1024, **COMMON)
def run_on_l40s(model_keys: list, smoke: bool) -> list:
    return run_remote(model_keys, smoke)


@app.function(gpu="A100-80GB", memory=64 * 1024, **COMMON)
def run_on_a100_80gb(model_keys: list, smoke: bool) -> list:
    return run_remote(model_keys, smoke)


RUNNERS = {"L40S": run_on_l40s, "A100-80GB": run_on_a100_80gb}


@app.local_entrypoint()
def main(models: str = "", smoke: bool = False):
    keys = [m.strip() for m in models.split(",") if m.strip()]
    build_commands(keys, smoke)          # refuses an empty, unknown or mixed-GPU list before anything starts
    gpu = GPU_FOR_MODEL[keys[0]]
    print(f"{gpu}: {', '.join(keys)}{' (smoke, 2 questions)' if smoke else ''}")
    problems = RUNNERS[gpu].remote(keys, smoke)
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    print("SMOKE PASSED" if smoke else f"DONE: summaries are in the volume folder {OUT_DIR}")
