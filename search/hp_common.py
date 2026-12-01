"""Shared pieces for tuning (Optuna), grid sweeps and the matrix runner.

The ONLY function to replace is run_condition(). Everything else stays.

Split rule:
- TEST ids = the first TEST_SIZE questions in dataset order. This matches the
  existing n=300 runs, so new numbers stay comparable. (Claude Code: confirm
  the old runs really used the first 300 in loader order.)
- DEV ids = DEV_SIZE questions drawn with a fixed seed from the rest of the pool.
  Dev and test never overlap. Tune on dev only. Report on test only.
"""
import json
import os
import random
import subprocess
import time

TEST_SIZE = 300
DEV_SIZE = 100
SPLIT_SEED = 1234

# Arms whose settings come from the design. They are NEVER tuned.
CONTROL_ARMS = {"none", "wrong", "zeroed", "random"}

# Pool size per dataset (number of questions the loader can serve).
# VERIFY these against the real loaders before tuning.
POOL_SIZE = {
    "hotpotqa": 7405,
    "2wiki": 12576,
    "longctx": 2000,
    "gsm8k": 1319,
}


def get_question_ids(dataset, split):
    """Return the question ids for 'test' or 'dev' of one dataset."""
    pool = POOL_SIZE[dataset]
    if pool < TEST_SIZE + DEV_SIZE:
        raise ValueError(f"{dataset}: pool {pool} is too small for test + dev")

    if split == "test":
        return list(range(TEST_SIZE))

    if split == "dev":
        rest = list(range(TEST_SIZE, pool))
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
    """STUB. Replace with a call into the real harness (protocol v2 switches ON).

    params holds: model, dataset, layout, relay ('cache' or 'text'), arm,
    and generation settings (max_new_tokens, prompt_template, few_shot, thinking).

    Must return a list with one 1 or 0 per question, same order as question_ids.
    The real version must also log, per question: every agent's exact prompt,
    output, score, seed, model, package versions, git commit and wall time.
    """
    base = {"real": 0.50, "none": 0.19, "wrong": 0.17,
            "zeroed": 0.12, "random": 0.11}.get(params.get("arm", "real"), 0.3)
    if params.get("relay") == "text":
        base -= 0.03
    base += 0.0003 * params.get("max_new_tokens", 256)
    base -= 0.01 * params.get("pad_len", 0)
    prob = max(0.02, min(0.95, base))

    results = []
    for qid in question_ids:
        rng = random.Random(f"{seed}-{qid}-{sorted(params.items())}")
        results.append(1 if rng.random() < prob else 0)
    return results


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
