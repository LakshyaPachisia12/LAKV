"""Checks used by scripts/run_acl_wave_c.ps1 (RESULTS_LOG.md R-065). CPU only, no model. Exit code 0 = every check passed.

  python scripts/verify_wave_c.py smoke            after the five 10-question smoke cells (the fail-fast gate)
  python scripts/verify_wave_c.py smoke1 <cell_id> the same checks for one smoke cell (R-089 Mistral GSM8K)
  python scripts/verify_wave_c.py cell <cell_id>   after a full cell: every arm holds the cell's questions

A "wrong" arm may leave a question unscored when no donor is within 5% of the real stream length in both channels; the
count is printed. Any other unscored row (out of memory included) fails the check.
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "search"))
sys.path.insert(0, str(HERE))

import run_matrix  # noqa: E402
from harness.condition_plan import make_plan  # noqa: E402
from harness.condition_runner import condition_log_path, read_log  # noqa: E402

SMOKE_CELLS = ("wavec_smoke_b1_gsm8k_qwen25", "wavec_smoke_zeroed_gsm8k_qwen25", "wavec_smoke_masked_gsm8k_qwen25",
               "wavec_smoke_b1_mmlupro_qwen25", "wavec_smoke_fanin_mmlupro_qwen25")
MIN_PARSED = 0.8        # share of intact-arm outputs the scorer could read an answer from
MAX_LIMIT_RATE = 0.5    # share of questions where any agent used all 512 tokens
# Far below any plausible accuracy: these catch a broken prompt or parser, not a weak model.
MIN_CORRECT = {"wavec_smoke_b1_gsm8k_qwen25": 3, "wavec_smoke_b1_mmlupro_qwen25": 2, "wavec_smoke_b1_gsm8k_mistral": 2}

failures = []


def check(ok, message):
    print(("  ok    " if ok else "  FAIL  ") + message)
    if not ok:
        failures.append(message)
    return ok


def load_cell(cell_id):
    matrix = run_matrix.load_matrix(str(ROOT / "configs" / "matrix.yaml"))
    cell = next(c for c in matrix["cells"] if c["id"] == cell_id)
    return cell, matrix["models"][cell["model"]]["name"]


def arm_params(cell, model_name, arm):
    """The params run_matrix.py builds for one arm."""
    arm_name, relay = run_matrix.split_arm(arm)
    params = {"model": model_name, "dataset": cell["dataset"], "layout": cell["layout"], "relay": relay, "arm": arm_name}
    previous = os.getcwd()
    os.chdir(ROOT)   # frozen settings are read relative to the repo
    try:
        params.update(run_matrix.settings_for(model_name, run_matrix.settings_relay(cell, relay), allow_default=False))
    finally:
        os.chdir(previous)
    params.update(cell.get("overrides", {}))
    return params


def question_log(cell, model_name, arm, qids, log_root):
    """{qid: per-question log row} of one arm, for the given questions (a later row of a qid wins)."""
    path = condition_log_path(make_plan(arm_params(cell, model_name, arm)), 0, log_root)
    rows = {row["qid"]: row for row in read_log(path)}
    return {q: rows[q] for q in qids if q in rows}


def expected_qids(cell, n):
    first = cell["qid_range"][0] if "qid_range" in cell else cell.get("offset", 0)
    return list(range(first, first + n))


def verify_cell(cell_id, root=ROOT, smoke=False):
    cell, model_name = load_cell(cell_id)
    qids = expected_qids(cell, cell["n"])
    folder = root / "results" / ("matrix_smoke" if smoke else "matrix") / cell_id
    print(f"{cell_id}: questions {qids[0]}-{qids[-1]} in every arm")
    for arm in cell["arms"]:
        rows = {r["qid"]: r for r in read_log(folder / (arm.replace("@", "_") + ".jsonl"))}
        check(set(rows) == set(qids), f"{arm}: {len(rows)} unique qids, exactly {qids[0]}-{qids[-1]} (want {len(qids)})")
        unscored = sorted(q for q, r in rows.items() if r.get("correct") is None)
        if not arm.startswith("wrong"):
            check(not unscored, f"{arm}: every row is scored  {unscored[:5]}")
        elif unscored:
            logs = question_log(cell, model_name, arm, unscored, root / "logs" / "run_condition")
            other = [q for q in unscored if not str(logs.get(q, {}).get("skip_reason", "")).startswith("no donor")]
            check(not other, f"{arm}: every unscored row is a missing donor  {other[:5]}")
            print(f"  info  {arm}: {len(unscored)}/{len(qids)} questions have no length-matched donor")


def check_intact_arm(label, rows, n):
    parsed = sum(1 for r in rows.values() if r.get("predicted") not in (None, ""))
    check(parsed >= MIN_PARSED * n, f"{label}: an answer was parsed on {parsed}/{n} (need {MIN_PARSED:.0%})")
    capped = sum(1 for r in rows.values() if any(r.get(f"hit_limit_agent{i}") for i in range(3)))
    check(capped <= MAX_LIMIT_RATE * n, f"{label}: an agent hit the token limit on {capped}/{n} (<= {MAX_LIMIT_RATE:.0%})")


def smoke_chain(cell, model_name, logs):
    for arm, rows in logs.items():
        if cell["overrides"].get("frac_zeroed"):
            changed = [q for q, r in rows.items() if r.get("audit_logs")]
            check(len(changed) == len(rows), f"{cell['id']}: the cache was damaged on {len(changed)}/{len(rows)} questions")
            continue
        check_intact_arm(f"{cell['id']} {arm}", rows, cell["n"])
        short = [q for q, r in rows.items()
                 if len(r.get("agents", [])) != 3 or any(r["question"] not in a["prompt"] for a in r["agents"])]
        check(not short, f"{cell['id']} {arm}: all three agents see the whole question  {short[:5]}")
    if cell["overrides"].get("content_matched"):
        unmeasured = [q for q, r in logs["real"].items() if not r.get("b1_relay")]
        check(not unmeasured, f"{cell['id']} real: the relayed stream lengths are logged (the wrong arms need them)  {unmeasured[:5]}")
        correct = sum(1 for r in logs["real"].values() if r.get("score") == 1)
        floor = MIN_CORRECT[cell["id"]]
        check(correct >= floor, f"{cell['id']} real: {correct}/{cell['n']} correct (sanity floor {floor})")


def smoke_fanin(cell, logs):
    n = cell["n"]
    for arm, rows in logs.items():
        if arm != "none":
            check_intact_arm(f"fan-in {arm}", rows, n)
    real, concat, aligned = logs["real"], logs["merge_concat"], logs["merge_right_aligned"]
    bad = [q for q, r in real.items()
           if len(r.get("agents", [])) != 3 or "Options:\nA. " not in r["agents"][0]["prompt"]
           or "Options:\nF. " not in r["agents"][1]["prompt"] or "Options:" in r["agents"][2]["prompt"]]
    check(not bad, f"fan-in real: child 0 reads from A, child 1 from F, the aggregator sees no options  {bad[:5]}")
    shared = [q for q in concat if q in real]
    same = [q for q in shared if concat[q]["agents"][-1]["gen_ids"] == real[q]["agents"][-1]["gen_ids"]]
    check(len(same) == n, f"merge_concat == real: same aggregator token ids on {len(same)}/{n} (must be {n}/{n})")
    wrong = []
    for q, r in aligned.items():
        merge = next((a for a in r.get("audit_logs", []) if a.get("mode") == "merge"), None)
        if not merge or merge.get("strategy") != "right_aligned" or len(merge.get("child_cache_lens", [])) != 2:
            wrong.append(q)
    check(not wrong, f"merge_right_aligned: every merge log lists 2 right-aligned children  {wrong[:5]}")


def smoke(root=ROOT, cells=SMOKE_CELLS):
    for cell_id in cells:
        verify_cell(cell_id, root, smoke=True)
        cell, model_name = load_cell(cell_id)
        qids = expected_qids(cell, cell["n"])
        logs = {arm: question_log(cell, model_name, arm, qids, root / "logs" / "run_condition") for arm in cell["arms"]}
        incomplete = [arm for arm, rows in logs.items() if len(rows) != len(qids)]
        if not check(not incomplete, f"{cell_id}: a per-question log row for every question  {incomplete}"):
            continue
        skipped = [(arm, q, r["skip_reason"]) for arm, rows in logs.items() for q, r in rows.items() if r.get("skip_reason")]
        if not check(not skipped, f"{cell_id}: no skipped question  {skipped[:3]}"):
            continue
        for arm, rows in logs.items():
            print(f"  info  {arm}: {sum(1 for r in rows.values() if r.get('score') == 1)}/{len(rows)} correct")
        if cell["layout"] == "fanin":
            smoke_fanin(cell, logs)
        else:
            smoke_chain(cell, model_name, logs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke")
    sub.add_parser("smoke1").add_argument("cell_id")   # the smoke checks for one smoke cell (R-089)
    sub.add_parser("cell").add_argument("cell_id")
    args = ap.parse_args()
    if args.cmd == "smoke":
        smoke()
    elif args.cmd == "smoke1":
        smoke(cells=(args.cell_id,))
    else:
        verify_cell(args.cell_id)
    print("\nRESULT: " + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED"))
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
