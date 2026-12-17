"""Run the experiment matrix, one machine at a time.

Examples:
  python scripts/run_matrix.py --plan                     # hours per machine and tier
  python scripts/run_matrix.py --machine A --print_tuning # tuning commands for machine A
  python scripts/run_matrix.py --machine A --smoke        # n=5 per arm, every cell on A
  python scripts/run_matrix.py --machine A --tier 1       # real run, tier 1 only
  python scripts/run_matrix.py --cell chain_qwen25_hotpot # one cell

Resumable: results are saved one line per question in
results/matrix/<cell>/<arm>.jsonl, and finished questions are skipped.
"""
import os

# Before torch is imported anywhere (harness/determinism.py): cuBLAS reads this when the CUDA context is created.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "search"))

from hp_common import (append_row, delete_donor_pools, get_question_ids,  # noqa: E402
                       load_frozen, load_rows, run_condition_results,
                       unsupported_reason)

CHUNK = 25
SMOKE_N = 5
# Used ONLY for --smoke and --dry_run before tuning has produced frozen settings.
DEFAULT_SETTINGS = {"prompt_template": "v2_neutral_b", "max_new_tokens": 512, "few_shot": 0}


def load_matrix(path):
    with open(path) as f:
        return yaml.safe_load(f)


def split_arm(arm):
    """'wrong@text' -> ('wrong', 'text'); 'wrong' -> ('wrong', 'cache')."""
    if "@" in arm:
        name, relay = arm.split("@")
        return name, relay
    return arm, "cache"


def check_one_machine_per_model(matrix):
    """Every model must be pinned to exactly one machine."""
    for key, model in matrix["models"].items():
        if model.get("machine") not in matrix["machines"]:
            raise ValueError(f"model {key} has no valid machine")
    # The machines are not connected, so light tuning may only inherit
    # from a core model tuned on the same machine.
    for job in matrix["tuning"]:
        if job["mode"] == "light":
            own = matrix["models"][job["model"]]["machine"]
            parent = matrix["models"][job["inherit"]]["machine"]
            if own != parent:
                raise ValueError(f"{job['model']} inherits from another machine ({job['inherit']})")


def select_cells(matrix, machine, max_tier, cell_id):
    chosen = []
    for cell in matrix["cells"]:
        cell_machine = matrix["models"][cell["model"]]["machine"]
        if cell_id and cell["id"] != cell_id:
            continue
        if cell.get("optional") and not cell_id:
            continue   # an optional cell runs only when it is named with --cell
        if machine and cell_machine != machine:
            continue
        if max_tier and cell["tier"] > max_tier:
            continue
        chosen.append(cell)
    return chosen


def print_plan(matrix):
    totals = {}
    for cell in matrix["cells"]:
        machine = matrix["models"][cell["model"]]["machine"]
        key = (machine, f"tier {cell['tier']}")
        totals[key] = totals.get(key, 0) + cell["est_hours"]
    for job in matrix["tuning"]:
        machine = matrix["models"][job["model"]]["machine"]
        key = (machine, "tuning")
        totals[key] = totals.get(key, 0) + job["est_hours"]
    for grid in matrix.get("grids", []):
        key = (grid["machine"], f"tier {grid['tier']} (grids)")
        totals[key] = totals.get(key, 0) + grid["est_hours"]

    print(f"{'machine':<8}{'block':<20}{'est hours':>10}")
    for machine in sorted(matrix["machines"]):
        machine_total = 0
        for key in sorted(totals):
            if key[0] == machine:
                print(f"{machine:<8}{key[1]:<20}{totals[key]:>10.1f}")
                machine_total += totals[key]
        print(f"{machine:<8}{'TOTAL':<20}{machine_total:>10.1f}  (~{machine_total / 24:.1f} days)\n")


def print_tuning(matrix, machine):
    """Tuning commands, core models first so light jobs can inherit."""
    jobs = sorted(matrix["tuning"], key=lambda j: 0 if j["mode"] == "full" else 1)
    for job in jobs:
        model = matrix["models"][job["model"]]
        if machine and model["machine"] != machine:
            continue
        for relay in ["text", "cache"]:
            cmd = f"python search/search_optuna.py --model {model['name']} --relay {relay}"
            if job["mode"] == "full":
                cmd += " --mode full"
            else:
                parent = matrix["models"][job["inherit"]]["name"]
                cmd += f" --mode light --inherit {parent}"
            print(cmd)


def settings_for(model_name, relay, allow_default):
    try:
        settings = load_frozen(model_name, relay)
    except FileNotFoundError:
        if not allow_default:
            raise
        print(f"  WARNING: no frozen settings for {model_name}; using defaults (smoke/dry run only)")
        settings = DEFAULT_SETTINGS
    return {k: v for k, v in settings.items() if not k.startswith("_")}


def settings_relay(cell, relay):
    """Which frozen settings an arm uses. A content-matched (B1) cell compares the two
    channels, so all its arms use the cache settings."""
    if cell.get("overrides", {}).get("content_matched"):
        return "cache"
    return relay


def cell_question_ids(cell):
    """The cell's questions: n consecutive test questions starting at `offset` (default 0, the first n).

    A cell with `qid_range: [first, last]` names its questions itself and may leave the test split (Wave A, R-064;
    ported from exp/acl-next for R-077)."""
    if "qid_range" in cell:
        first, last = cell["qid_range"]
        if "offset" in cell or last - first + 1 != cell["n"] or first < 0:
            raise ValueError(f"{cell['id']}: qid_range {cell['qid_range']} must hold exactly n={cell['n']} questions, without offset")
        return list(range(first, last + 1))
    ids = get_question_ids(cell["dataset"], "test")
    offset = cell.get("offset", 0)
    if offset:
        ids = ids[offset:offset + cell["n"]]
        if len(ids) != cell["n"]:
            raise ValueError(f"{cell['id']}: offset {offset} + n {cell['n']} runs past the end of the test questions")
        return ids
    return ids[:cell["n"]]


def run_cell(cell, model_name, smoke, dry_run):
    """Run every arm of a cell. Returns the arms that the harness cannot run."""
    blocked = []
    finished_params = []
    question_ids = cell_question_ids(cell)
    if cell.get("offset") or "qid_range" in cell:
        print(f"  questions {question_ids[0]}-{question_ids[-1]} (n {cell['n']})")
    if smoke:
        question_ids = question_ids[:SMOKE_N]
    folder = os.path.join("results", "matrix_smoke" if smoke else "matrix", cell["id"])

    for arm in cell["arms"]:
        arm_name, relay = split_arm(arm)
        params = {"model": model_name, "dataset": cell["dataset"], "layout": cell["layout"],
                  "relay": relay, "arm": arm_name}
        params.update(settings_for(model_name, settings_relay(cell, relay),
                                   allow_default=smoke or dry_run))
        params.update(cell.get("overrides", {}))

        reason = unsupported_reason(params)
        if reason:
            blocked.append(f"{cell['id']} / {arm}")
            print(f"  {arm:<16} NOT IMPLEMENTED: {reason}")
            continue
        if dry_run:
            print(f"  {arm:<16} {params}")
            continue

        finished_params.append(params)
        out = os.path.join(folder, arm.replace("@", "_") + ".jsonl")
        done = {row["qid"] for row in load_rows(out)}
        todo = [q for q in question_ids if q not in done]
        print(f"  {arm:<16} {len(done)} done, {len(todo)} to go")

        started = time.time()
        finished = 0
        for start in range(0, len(todo), CHUNK):
            chunk = todo[start:start + CHUNK]
            results = run_condition_results(params, chunk, seed=0)
            for qid, result in zip(chunk, results):
                row = {"cell": cell["id"], "arm": arm, "qid": qid, "params": params}
                row["correct"] = result.pop("score")
                row.update(result)  # hit_limit_agent0/1/2
                append_row(out, row)
            finished += len(chunk)
            per_q = (time.time() - started) / finished
            eta_min = per_q * (len(todo) - finished) / 60
            print(f"    {finished}/{len(todo)}  {per_q:.1f}s per question  ETA {eta_min:.0f} min")

    # Reached only when every arm above is done: a crash keeps the pools for the rerun.
    for params in finished_params:
        delete_donor_pools(params)
    return blocked


def main():
    global SMOKE_N
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", default="configs/matrix.yaml")
    parser.add_argument("--machine", choices=["A", "B"])
    parser.add_argument("--tier", type=int, help="run tiers up to and including this one")
    parser.add_argument("--cell")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--print_tuning", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke_n", type=int, default=SMOKE_N, help="questions per arm with --smoke")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    SMOKE_N = args.smoke_n

    matrix = load_matrix(args.matrix)
    check_one_machine_per_model(matrix)

    if args.plan:
        print_plan(matrix)
        return
    if args.print_tuning:
        print_tuning(matrix, args.machine)
        return

    cells = select_cells(matrix, args.machine, args.tier, args.cell)
    if not cells:
        raise SystemExit("no cells match")
    cells.sort(key=lambda c: c["tier"])
    blocked = []
    for cell in cells:
        model_name = matrix["models"][cell["model"]]["name"]
        print(f"\n== {cell['id']} (tier {cell['tier']}, {model_name}, n={cell['n']})")
        blocked += run_cell(cell, model_name, args.smoke, args.dry_run)

    total = sum(len(cell["arms"]) for cell in cells)
    print(f"\n{total - len(blocked)} of {total} arms can run; {len(blocked)} are NOT IMPLEMENTED")
    if blocked and not args.dry_run:
        raise SystemExit("some arms did not run: see the NOT IMPLEMENTED lines above")


if __name__ == "__main__":
    main()
