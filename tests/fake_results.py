"""Fake result files in the real formats, for testing scripts/make_tables.py (no model, no GPU).

Matrix rows (results/matrix/<cell>/<arm>.jsonl): cell, arm, qid, params, correct, hit_limit_agent0/1/2.
Grid rows (results/grids/<name>.jsonl): params, split, seed, question_ids, correct, n, n_not_scored, accuracy.

Every outcome follows a simple rule of the question number, so a test can count the answers by hand (N = 40):
  real       right when qid % 4 != 0           30 right
  none       right when qid % 5 == 0            8 right
  wrong      right when qid % 10 == 3           4 right
  zeroed     never right                        0 right
  random     right when qid % 20 == 1           2 right; the Finalizer hits its limit on every even qid (20)
  real@text  same as real, except qid 1 is wrong
"""
import json
import os

N_QUESTIONS = 40
CORE_ARMS = ["real", "real@text", "none", "wrong", "zeroed", "random"]


def is_right(arm, qid):
    if arm == "real":
        return qid % 4 != 0
    if arm == "real@text":
        return qid % 4 != 0 and qid != 1
    if arm == "none":
        return qid % 5 == 0
    if arm == "wrong":
        return qid % 10 == 3
    if arm == "zeroed":
        return False
    if arm == "random":
        return qid % 20 == 1
    if arm == "one_child_wrong_c0":
        return qid % 4 != 0 and qid % 8 != 1
    raise ValueError(arm)


def hits_limit(arm, qid):
    return arm == "random" and qid % 2 == 0


def matrix_row(cell, arm, qid, params, article=None):
    row = {"cell": cell, "arm": arm, "qid": qid, "params": params,
           "correct": 1 if is_right(arm, qid) else 0,
           "hit_limit_agent0": False, "hit_limit_agent1": False, "hit_limit_agent2": hits_limit(arm, qid),
           "logged_at": "2026-12-01 10:00:00", "git_commit": "abc1234"}
    if article is not None:
        row["article_id"] = article
    return row


def write_cell(matrix_dir, cell, params, arms, with_articles=False, none_scored=()):
    """Write results/matrix/<cell>/<arm>.jsonl for each arm. none_scored: qids written with correct=None."""
    folder = os.path.join(matrix_dir, cell)
    os.makedirs(folder, exist_ok=True)
    for arm in arms:
        base_params = dict(params, relay="text" if "@" in arm else "cache", arm=arm.split("@")[0])
        with open(os.path.join(folder, arm.replace("@", "_") + ".jsonl"), "w") as f:
            for qid in range(N_QUESTIONS):
                article = f"art{qid // 10}" if with_articles else None
                row = matrix_row(cell, arm, qid, base_params, article)
                if qid in none_scored:
                    row["correct"] = None
                f.write(json.dumps(row) + "\n")


def grid_row(params, correct, question_ids):
    scored = [c for c in correct if c is not None]
    return {"params": params, "split": "test", "seed": 0, "question_ids": question_ids, "correct": correct,
            "n": len(scored), "n_not_scored": len(correct) - len(scored),
            "accuracy": sum(scored) / len(scored) if scored else None}


def write_grids(grids_dir):
    """A C1 grid (frac_zeroed x mask_damaged) and a C2 grid (hidden_gold x arm), 20 questions each."""
    os.makedirs(grids_dir, exist_ok=True)
    ids = list(range(20))
    fixed = {"model": "Qwen/Qwen2.5-7B-Instruct", "dataset": "hotpotqa", "layout": "chain", "relay": "cache"}
    with open(os.path.join(grids_dir, "c1_dose_fake.jsonl"), "w") as f:
        for frac in [0.0, 0.1, 0.4]:
            for masked in [False, True]:
                right = 20 - int(frac * 30) + (3 if masked else 0)   # masked is better than unmasked when frac > 0
                correct = [1 if i < min(right, 20) else 0 for i in ids]
                f.write(json.dumps(grid_row(dict(fixed, arm="real", frac_zeroed=frac, mask_damaged=masked),
                                            correct, ids)) + "\n")
    with open(os.path.join(grids_dir, "c2_need_fake.jsonl"), "w") as f:
        for hidden in [0, 1, 2, "all_passages"]:
            for arm, base in [("real", 18), ("none", 4), ("wrong", 2)]:
                right = base if hidden != 0 or arm == "real" else base + 10
                correct = [1 if i < right else 0 for i in ids]
                f.write(json.dumps(grid_row(dict(fixed, arm=arm, hidden_gold=hidden), correct, ids)) + "\n")


def write_fake_results(matrix_dir, grids_dir):
    """Three cells (chain HotpotQA, chain long-context with articles, fan-in) and two grids."""
    chain = {"model": "Qwen/Qwen2.5-7B-Instruct", "dataset": "hotpotqa", "layout": "chain", "max_new_tokens": 256}
    write_cell(matrix_dir, "chain_qwen25_hotpot", chain, CORE_ARMS)
    write_cell(matrix_dir, "longctx_qwen25", dict(chain, dataset="longctx"), ["real", "none", "wrong"],
               with_articles=True)
    fanin = dict(chain, layout="fanin")
    write_cell(matrix_dir, "fanin_qwen25_hotpot", fanin, ["real", "one_child_wrong_c0", "none"])
    write_grids(grids_dir)
