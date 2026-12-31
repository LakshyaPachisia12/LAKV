"""Run matrix cells on Modal (RESULTS_LOG.md R-056): Llama-3.1-8B on an L40S, Qwen2.5-14B on an A100-80GB.

One-time setup on the machine you launch from:
    pip install modal
    modal setup
    modal secret create huggingface-secret HF_TOKEN=<your token>     # the token's account needs access to Llama-3.1

Run from the repo root:
    modal run scripts/modal_runner.py --smoke                        # 10 questions of all four cloud cells
    modal run scripts/modal_runner.py --cells b1_llama31_hotpot      # one full cell (comma-separate for several)
    modal run --detach scripts/modal_runner.py --cells <cell>        # keeps running if this computer disconnects (one cell group)
    python scripts/modal_runner.py pull                              # download results and logs into LAKV_backup

Everything a run writes lives on the Modal Volume `lakv-vol` (results/matrix, results/matrix_smoke, results/matrix_pools,
logs/run_condition, and the Hugging Face cache), so running the same command again resumes from the finished questions.
No region is pinned, so there is no region price multiplier.
"""

import json
import os
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
REMOTE_ROOT = "/root/lakv"
VOLUME_NAME = "lakv-vol"
SECRET_NAME = "huggingface-secret"
MOUNT = "/vol"
# folders (relative to the repo) that a run writes and that must survive the container
PERSISTED = ("results/matrix", "results/matrix_smoke", "results/matrix_pools", "logs/run_condition")
PULLED = ("results/matrix", "results/matrix_smoke", "logs/run_condition")      # donor pools are large and rebuildable
# only these are uploaded: code and configs, never docs, results, or anything else in the working folder
CODE_DIRS = ("lakv", "lakv_v2", "harness", "search", "scripts", "configs", "profiles")
CODE_FILES = ("run.py",)

GPU_FOR_MODEL = {"llama31": "L40S", "qwen25_14b": "A100-80GB", "olmo2": "L40S", "qwen25_cloud": "L40S"}
CLOUD_CELLS = ("b1_llama31_hotpot", "p2_fanin_merge_llama31_n300", "b1_qwen25_14b_hotpot", "p2_fanin_merge_qwen25_14b_n300")
SMOKE_N = 10
MAX_UNSCORED_WRONG = 3  # a wrong arm may leave this many smoke questions unscored (no length-matched donor)
VERIFIED_PREFIXES = ("lb_", "rc_", "bp_")  # cells that scripts/verify_exp3to6.py can gate (R-096 to R-099 families)
COMMIT_EVERY_S = 300

image = (
    modal.Image.debian_slim(python_version="3.12")
    # the versions pinned in requirements.txt and used on the 4090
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

app = modal.App("lakv-matrix", image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
COMMON = dict(volumes={MOUNT: volume}, secrets=[modal.Secret.from_name(SECRET_NAME, required_keys=["HF_TOKEN"])],
              timeout=24 * 60 * 60, cpu=4, memory=32 * 1024, retries=modal.Retries(max_retries=2, initial_delay=30.0))


def link_persisted_folders():
    """Point every folder a run writes to at the Volume."""
    for relative in PERSISTED:
        target = Path(MOUNT) / relative
        target.mkdir(parents=True, exist_ok=True)
        link = Path(REMOTE_ROOT) / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)


def verify_command(cell: str, smoke: bool):
    """The gate command for a cell of the novelty-wave families, or None for any other cell. Pure, so it is testable."""
    if not cell.startswith(VERIFIED_PREFIXES):
        return None
    return [sys.executable, "scripts/verify_exp3to6.py", cell] + (["--smoke"] if smoke else [])


def check_smoke(cell: str, arms: list, overrides: dict = None) -> list:
    """Mechanical checks only: 10 scored rows per arm; for fan-in, merge_concat gives the same outcomes as real."""
    problems, outcomes = [], {}
    for arm in arms:
        path = Path(REMOTE_ROOT) / "results" / "matrix_smoke" / cell / (arm.replace("@", "_") + ".jsonl")
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
        outcomes[arm] = {row["qid"]: row["correct"] for row in rows}
        scored = [v for v in outcomes[arm].values() if v is not None]
        print(f"  {arm:<22} {len(outcomes[arm])} rows, {len(scored)} scored, {sum(scored)} correct")
        # The wrong-donor arms leave a question unscored when no length-matched donor exists (R-101: 6 of 300 on
        # Mistral GSM8K; in a 10-question smoke on MMLU-Pro, 2 of 10). That is by design, so a wrong arm needs all
        # SMOKE_N rows present and at most MAX_UNSCORED_WRONG of them unscored; every other arm needs all scored.
        # band_op "wrong" (Experiment 5) takes the band from a length-matched donor, so it can leave a question unscored too
        is_wrong = arm.split("@")[0] == "wrong" or (overrides or {}).get("band_op") == "wrong"
        if is_wrong:
            if len(outcomes[arm]) != SMOKE_N or len(scored) < SMOKE_N - MAX_UNSCORED_WRONG:
                problems.append(f"{cell}/{arm}: {len(outcomes[arm])} rows, {len(scored)} scored, want {SMOKE_N} rows "
                                f"and at least {SMOKE_N - MAX_UNSCORED_WRONG} scored")
        elif len(scored) != SMOKE_N:
            problems.append(f"{cell}/{arm}: {len(scored)} scored rows, want {SMOKE_N}")
    if "merge_concat" in outcomes and outcomes["merge_concat"] != outcomes.get("real"):
        problems.append(f"{cell}: merge_concat differs from real")
    return problems


def run_cells_remote(cells: list, smoke: bool) -> list:
    """Inside the container: run each cell with scripts/run_matrix.py, committing the Volume as it goes."""
    import yaml

    link_persisted_folders()
    os.chdir(REMOTE_ROOT)
    matrix = {c["id"]: c for c in yaml.safe_load(Path("configs/matrix.yaml").read_text(encoding="utf-8"))["cells"]}
    subprocess.run(["nvidia-smi"], check=False)

    stop = threading.Event()

    def commit_regularly():
        while not stop.wait(COMMIT_EVERY_S):
            volume.commit()

    threading.Thread(target=commit_regularly, daemon=True).start()
    problems = []
    try:
        for cell in cells:
            command = [sys.executable, "scripts/run_matrix.py", "--cell", cell]
            if smoke:
                command += ["--smoke", "--smoke_n", str(SMOKE_N)]
            print(f"== {cell}{' (smoke)' if smoke else ''}", flush=True)
            code = subprocess.run(command).returncode
            volume.commit()
            if code != 0:
                problems.append(f"{cell}: run_matrix exit code {code}")
                if smoke:
                    continue
                break
            if smoke:
                problems += check_smoke(cell, matrix[cell]["arms"], matrix[cell].get("overrides"))
            gate = verify_command(cell, smoke)
            if gate is not None:
                print(f"== gate: {' '.join(gate[1:])}", flush=True)
                if subprocess.run(gate).returncode != 0:
                    problems.append(f"{cell}: verify_exp3to6 failed{' (smoke)' if smoke else ''}")
    finally:
        stop.set()
        volume.commit()
    return problems


@app.function(gpu="L40S", **COMMON)
def run_on_l40s(cells: list, smoke: bool) -> list:
    return run_cells_remote(cells, smoke)


@app.function(gpu="A100-80GB", **COMMON)
def run_on_a100_80gb(cells: list, smoke: bool) -> list:
    return run_cells_remote(cells, smoke)


RUNNERS = {"L40S": run_on_l40s, "A100-80GB": run_on_a100_80gb}


def group_by_gpu(cells: list, matrix_cells: dict) -> dict:
    """{gpu: [cells]} in the order given. Refuses a cell that is unknown or not a cloud model."""
    groups = {}
    for cell in cells:
        if cell not in matrix_cells:
            raise SystemExit(f"unknown cell: {cell}")
        model = matrix_cells[cell]["model"]
        if model not in GPU_FOR_MODEL:
            raise SystemExit(f"{cell} uses {model}, which is not a Modal model (paired cells stay on one machine)")
        groups.setdefault(GPU_FOR_MODEL[model], []).append(cell)
    return groups


def read_matrix_cells() -> dict:
    import yaml
    matrix = yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text(encoding="utf-8"))
    return {c["id"]: c for c in matrix["cells"]}


@app.local_entrypoint()
def main(cells: str = "", smoke: bool = False):
    names = [c.strip() for c in cells.split(",") if c.strip()]
    if not names:
        if not smoke:
            raise SystemExit("give --cells <id>[,<id>...], or --smoke to check all four cloud cells")
        names = list(CLOUD_CELLS)
    problems = []
    for gpu, group in group_by_gpu(names, read_matrix_cells()).items():
        print(f"{gpu}: {', '.join(group)}{' (smoke, 10 questions each)' if smoke else ''}")
        problems += RUNNERS[gpu].remote(group, smoke)
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    print("SMOKE PASSED" if smoke else "DONE")
    print("download with: python scripts/modal_runner.py pull")


def pull(destination: Path) -> int:
    """Copy results and logs from the Volume into `destination` (a new folder; nothing local is overwritten)."""
    destination.mkdir(parents=True, exist_ok=False)
    failures = 0
    for relative in PULLED:
        target = destination / Path(relative).parent
        target.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", "modal", "volume", "get", VOLUME_NAME, relative, str(target)]
        print(" ".join(command))
        failures += subprocess.run(command, env={**os.environ, "PYTHONUTF8": "1"}).returncode != 0
    print(f"downloaded to {destination}" if not failures else f"{failures} folder(s) failed (not created yet?): {destination}")
    return 1 if failures else 0


if __name__ == "__main__":
    if sys.argv[1:2] != ["pull"]:
        raise SystemExit(__doc__)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    where = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT.parents[1] / "LAKV_backup" / f"modal_{stamp}"
    sys.exit(pull(where))
