"""Experiment 1 fp32 gate check on a Modal L40S (RESULTS_LOG R-107). Wraps scripts/exp1_fp32_check.py; nothing here is a result.

Why Modal: a 7-8B model in fp32 needs about 30-33 GiB of weights, which does not fit the 24 GB RTX 4090. An L40S has 48 GB.

One-time staging from the machine that holds the original logs (CPU only; about 2 MB for K = 4):
    python scripts/exp1_fp32_check.py bundle --model all --k 4 --stage <new folder>
    modal volume put lakv-vol <new folder> /exp1_fp32_src
The bundle is sets.json (which questions disagreed in which gate pair) plus the saved real-arm children of those questions only.

Run (from the repo root; scripts/launch_modal_fp32_check.ps1 does smoke then full):
    modal run scripts/modal_fp32_check.py --smoke                      3 questions of Qwen2.5 K = 4, results in /exp1_fp32_out_smoke
    modal run --detach scripts/modal_fp32_check.py                      Qwen2.5-7B and Qwen3-8B at K = 4, results in /exp1_fp32_out
    modal volume get lakv-vol /exp1_fp32_out <local folder>             download the fp32 logs and summary.json
    python scripts/exp1_fp32_check.py report --model all --k 4 --sets_json <bundle>/sets.json --out <local folder>

The original logs are never written: the run reads the bundle and writes only under /exp1_fp32_out (or _smoke). Nothing is
overwritten on the volume: a rerun resumes from the questions already logged.
"""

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
SRC_DIR = f"{MOUNT}/exp1_fp32_src"
OUT_DIR = f"{MOUNT}/exp1_fp32_out"
SMOKE_OUT_DIR = f"{MOUNT}/exp1_fp32_out_smoke"
SMOKE_LIMIT = 3
COMMIT_EVERY_S = 300
CODE_DIRS = ("lakv", "lakv_v2", "harness", "search", "scripts", "configs", "profiles")   # as modal_runner.py
CODE_FILES = ("run.py",)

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

app = modal.App("lakv-fp32", image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)   # the existing volume; never create a new one here


def build_commands(models: str, ks: str, smoke: bool) -> list:
    """The one `exp1_fp32_check.py run` command a call executes (argv lists, relative to REMOTE_ROOT). Pure, so it is testable.

    models: qwen25, qwen3_8b or all; ks: comma-separated K. A smoke run is Qwen2.5 only, first SMOKE_LIMIT questions."""
    ks_list = [k.strip() for k in ks.split(",") if k.strip()]
    if not ks_list or not all(k.isdigit() for k in ks_list):
        raise SystemExit(f"--ks must be comma-separated integers, got {ks!r}")
    if models not in ("all", "qwen25", "qwen3_8b"):
        raise SystemExit(f"--models must be all, qwen25 or qwen3_8b, got {models!r}")
    command = ["python", "scripts/exp1_fp32_check.py", "run", "--model", "qwen25" if smoke else models,
               "--k", *ks_list, "--src_root", SRC_DIR, "--sets_json", f"{SRC_DIR}/sets.json",
               "--out", SMOKE_OUT_DIR if smoke else OUT_DIR]
    if smoke:
        command += ["--limit", str(SMOKE_LIMIT)]
    return [command]


def run_remote(commands: list) -> int:
    """Inside the container: run the commands from REMOTE_ROOT, committing the Volume as it goes. Returns the worst exit code."""
    os.chdir(REMOTE_ROOT)
    subprocess.run(["nvidia-smi"], check=False)
    if not Path(SRC_DIR, "sets.json").exists():
        raise SystemExit(f"{SRC_DIR}/sets.json is missing: stage the bundle first (see the top of scripts/modal_fp32_check.py)")
    stop = threading.Event()

    def commit_regularly():
        while not stop.wait(COMMIT_EVERY_S):
            volume.commit()

    threading.Thread(target=commit_regularly, daemon=True).start()
    worst = 0
    try:
        for command in commands:
            command = [sys.executable if command[0] == "python" else command[0], *command[1:]]
            print("RUN", " ".join(command), flush=True)
            worst = max(worst, subprocess.run(command).returncode)
    finally:
        stop.set()
        volume.commit()
    return worst


@app.function(gpu="L40S", volumes={MOUNT: volume}, secrets=[modal.Secret.from_name(SECRET_NAME, required_keys=["HF_TOKEN"])],
              timeout=8 * 60 * 60, cpu=4, memory=48 * 1024)
def fp32_check(commands: list) -> int:
    return run_remote(commands)


@app.local_entrypoint()
def main(models: str = "all", ks: str = "4", smoke: bool = False):
    commands = build_commands(models, ks, smoke)
    for command in commands:
        print(" ".join(command))
    code = fp32_check.remote(commands)
    out = SMOKE_OUT_DIR if smoke else OUT_DIR
    print(f"exit code {code}; results are in the volume folder {out} (summary.json, logs/run_condition)")
    if code != 0:
        raise SystemExit(code)
