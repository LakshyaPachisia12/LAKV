"""Shared pieces for tuning (Optuna), grid sweeps and the matrix runner.

run_condition() calls the real harness (harness/condition_runner.py).

Split rule:
- TEST ids = the first TEST_SIZE questions in dataset order. Checked 2026-12-01:
  the saved Qwen2.5 HotpotQA n=300 run used exactly these, and the n=100
  headline cells used the first 100 (every question and gold answer matches).
- DEV ids = DEV_SIZE questions drawn with a fixed seed from the rest of the pool.
  Dev and test never overlap. Tune on dev only. Report on test only.
"""
import json
import os
import random
import subprocess
import sys
import time

# The scripts in search/ and scripts/ also need the repo root, for harness/ and lakv/.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

TEST_SIZE = 300
DEV_SIZE = 100
DONOR_SIZE = 100   # the questions after the test split that the wrong arm takes its donors from (harness/condition_runner.py)
SPLIT_SEED = 1234

# Arms whose settings come from the design. They are NEVER tuned.
CONTROL_ARMS = {"none", "wrong", "zeroed", "random"}

# Pool size per dataset (number of questions the loader can serve).
# Checked against run.py's loaders on 2026-12-01: hotpotqa and 2wiki
# (validation split) and gsm8k (test split).
POOL_SIZE = {
    "hotpotqa": 7405,
    "2wiki": 12576,
    "longctx": 1279,  # QuALITY dev after the article split: 300 test + 100 donor + 879 dev (lakv/quality.py)
    "gsm8k": 1319,
    "mmlupro": 9981,  # MMLU-Pro test items with exactly 10 options, in a fixed shuffled order (lakv/mmlu_pro.py, 2026-12-11)
    "musique": 2417,  # MuSiQue-Ans validation, all answerable, in run.py's fixed shuffled order (checked 2026-12-07)
}


def get_question_ids(dataset, split):
    """Return the question ids for 'test' or 'dev' of one dataset."""
    pool = POOL_SIZE[dataset]
    if pool < TEST_SIZE + DONOR_SIZE + DEV_SIZE:
        raise ValueError(f"{dataset}: pool {pool} is too small for test + dev")

    if split == "test":
        return list(range(TEST_SIZE))

    if split == "dev":
        rest = list(range(TEST_SIZE + DONOR_SIZE, pool))   # never a donor question (QuALITY: never a donor article)
        rng = random.Random(f"{SPLIT_SEED}-{dataset}")
        rng.shuffle(rest)
        return sorted(rest[:DEV_SIZE])

    raise ValueError("split must be 'dev' or 'test'")


def check_tunable(params):
    """Stop any attempt to tune a control arm."""
    arm = params.get("arm", "real")
    if arm in CONTROL_ARMS:
        raise ValueError(f"arm '{arm}' is a control arm and must never be tuned")


def run_condition(params, question_ids, seed):
    """Run one condition on the real harness, with protocol v2 on (harness/condition_runner.py).

    params holds: model, dataset, layout, relay ('cache' or 'text'), arm,
    and generation settings (max_new_tokens, prompt_template, few_shot, thinking).

    Returns one score per question, in the order of question_ids: 1 or 0, or
    None if the question could not be scored (no length-matched donor, or out
    of memory). None is not a wrong answer: use scored_only() before averaging.

    Raises NotImplementedError if the harness cannot do what params ask for.
    The full log of every question is in logs/run_condition/.
    """
    return [result["score"] for result in run_condition_results(params, question_ids, seed)]


def run_condition_results(params, question_ids, seed):
    """Like run_condition(), but returns a dict per question: its score, and
    hit_limit_agent0/1/2 (True if that agent used its whole token budget
    without finishing, None if it did not run)."""
    from harness.condition_runner import run_on_real_harness
    return run_on_real_harness(params, question_ids, seed)


def delete_donor_pools(params):
    """Delete the donor pools of these params' model, dataset and settings. Call it when a cell is finished."""
    from harness.condition_runner import delete_donor_pools as delete
    freed = delete(params)
    if freed:
        print(f"  deleted donor pools ({freed / 1e6:.1f} MB)")


def unsupported_reason(params):
    """Why the harness cannot run these params, or None if it can. Loads nothing."""
    from harness.condition_plan import make_plan
    try:
        make_plan(params)
    except NotImplementedError as error:
        return str(error)
    return None


def scored_only(scores):
    """The scores without the questions that could not be scored (None)."""
    return [score for score in scores if score is not None]


def git_commit():
    """Current git commit, or 'unknown' outside a repo."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return "unknown"


def params_key(params, split, seed):
    """Stable text key, used to skip runs that are already done."""
    return json.dumps({"p": params, "split": split, "seed": seed}, sort_keys=True)


def load_rows(path):
    """Read a JSONL results file into a list of dicts."""
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_row(path, row):
    """Append one result line. One line per finished unit, so a crash loses nothing."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    row["logged_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    row["git_commit"] = git_commit()
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def frozen_path(model):
    """Where the frozen generation settings for one model live."""
    short = model.split("/")[-1]
    return os.path.join("configs", "frozen", f"{short}.json")


def load_frozen(model, relay):
    """Frozen settings for a model and relay channel. Control arms use the cache ones."""
    path = frozen_path(model)
    if not os.path.exists(path):
        raise FileNotFoundError(f"no frozen settings for {model}: run tuning first ({path})")
    with open(path) as f:
        frozen = json.load(f)
    return frozen[relay]
