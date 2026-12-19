"""Estimate GPU hours for configs/matrix.yaml from measured smoke timings.

  python scripts/estimate_hours.py              # print the plan per machine, and the cut options
  python scripts/estimate_hours.py --write      # also write est_hours back into configs/matrix.yaml
  python scripts/estimate_hours.py --budget_days 20 --thinking_multiplier 3

Everything is seconds per question times n, plus one-off costs per cell. The only measured numbers are SMOKE_SECONDS
(RTX 4090, Qwen2.5-7B, chain, HotpotQA, n=5). Everything else is an ASSUMPTION listed in print_assumptions(), and the
script prints them next to the plan. Nothing here is cut: the cut options are only listed.
"""
import argparse
import os
import re
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

# ── measured: smoke run on the 4090, Qwen2.5 chain, HotpotQA, seconds per question (n=5) ────────────────────────
SMOKE_N = 5
SMOKE_SECONDS = {
    "real": 22.1,    # includes warm-up
    "text": 8.9,     # real@text
    "none": 8.9,
    "wrong": 184.4,  # includes building the 100-chain donor list, about 15 minutes, once per cell
    "zeroed": 19.0,
    "random": 37.6,  # hits the token limit
}

DONOR_COUNT = 100        # donor chains built before a wrong arm runs (harness/condition_runner.py)
DEV_SIZE = 100           # tuning runs on the dev split (search/hp_common.py)
FULL_TUNING_COMBOS = 14  # 2 templates x 7 token budgets (search/search_optuna.py)
LIGHT_TUNING_COMBOS = 3  # 3 token budgets
CHAIN_GENERATIONS = 3    # Reasoner, Verifier, Finalizer

# ── assumptions (not measured) ──────────────────────────────────────────────────────────────────────────────────
# Parameters in billions. Decode is memory-bound, so time per token is taken as proportional to the weights.
MODEL_PARAMS_B = {"qwen25": 7.6, "llama31": 8.0, "qwen25_14b": 14.7, "mistral": 7.25, "qwen3_4b": 4.0, "qwen3_8b": 8.2, "olmo2": 7.3}
REFERENCE_PARAMS_B = 7.6  # Qwen2.5-7B, the model of the smoke run

# Speed of each machine relative to the 4090 (1.0). Machine B's GPU is not decided yet.
MACHINE_SPEED = {"A": 1.0, "B": 1.0, "C": 1.0}   # C (Modal): assumed 4090 speed, not measured

# Generation calls per question of one delegation session, by arm kind: mean root turns + mean llm_query calls,
# from the pre-v2 RLM+KV runs (CLAUDE.md legacy finding 18, run_20260916_203322). Not measured under protocol v2.
# none and text were not in that table: none uses the zeroed value, text the real value.
DELEGATION_GENERATIONS = {
    "real": 7.72 + 1.38,
    "text": 7.72 + 1.38,
    "none": 9.46 + 0.76,
    "wrong": 8.48 + 1.12,
    "zeroed": 9.46 + 0.76,
    "random": 9.60 + 0.66,
}

# QuALITY: the Reasoner reads the whole article (mean 5555 tokens, logs/QUALITY_LENGTHS.md). Extra seconds per
# question for that prefill on the 4090, for a 7.6B model. A guess.
LONGCTX_PREFILL_SECONDS = 3.0

# Qwen3 thinking mode writes a long <think> block in every hop. Multiplier on a question's time. A guess.
THINKING = {"multiplier": 5.0}   # a dict, so --thinking_multiplier can change it at run time

BUDGET_DAYS = 20
SECONDS_PER_HOUR = 3600.0


# ── costs of one chain question, derived from the smoke run ─────────────────────────────────────────────────────

def chain_costs(smoke=SMOKE_SECONDS, smoke_n=SMOKE_N, donor_count=DONOR_COUNT):
    """Steady seconds per chain question for each arm kind, plus the one-off costs, for Qwen2.5 on the 4090.

    - real is taken equal to text: the smoke 'real' time includes warm-up, so it is not a steady number.
    - warm-up is whatever the smoke real arm took beyond that, over its n questions (once per cell).
    - donor build is donor_count chains at the real cost (the smoke note says about 15 minutes).
    - wrong is the smoke total minus the donor build. If that falls below the none arm it is not credible (a wrong
      question cannot be cheaper than none), so none's cost is used instead.
    """
    real = smoke["text"]
    donor_build = donor_count * real
    wrong_derived = (smoke["wrong"] * smoke_n - donor_build) / smoke_n
    floor_applied = wrong_derived < smoke["none"]
    return {
        "real": real,
        "text": smoke["text"],
        "none": smoke["none"],
        "wrong": max(wrong_derived, smoke["none"]),
        "zeroed": smoke["zeroed"],
        "random": smoke["random"],
        "warmup_seconds": (smoke["real"] - real) * smoke_n,
        "wrong_derived": wrong_derived,
        "wrong_floor_applied": floor_applied,
    }


# ── arms ────────────────────────────────────────────────────────────────────────────────────────────────────────

FANIN_ARM_KINDS = {
    "one_child_wrong_c0": "wrong",
    "one_child_wrong_c1": "wrong",
    "one_child_none_c0": "none",
    "one_child_none_c1": "none",
    "shift_control": "real",
    "reverse_merge": "real",
    "fanin_text_ids": "real",
    # paper 2 merge arms: no child is generated again (exact replay), so "real" over-estimates them (conservative).
    "merge_concat": "real",
    "merge_right_aligned": "real",
    "merge_reencode": "real",
    "merge_reencode_evidence": "real",
    "merge_bias_b1": "real",
    "merge_bias_b2": "real",
    "merge_bias_b4": "real",
    "merge_left_aligned": "real",
    "merge_right_gap500": "real",
    "merge_right_gap1000": "real",
    # ACL order-swap arms (R-033): replay of the saved children, reversed
    "merge_concat_rev": "real",
    "merge_right_aligned_rev": "real",
    # KIVI fan-in arms (R-067): the same replay, plus quantizing each child
    "merge_concat_kivi": "real",
    "merge_right_aligned_kivi": "real",
    "merge_right_aligned_kivi_rev": "real",
    # R-072 ablation arms: the same replay, each child quantized another way
    "merge_right_aligned_int8": "real",
    "merge_right_aligned_kivi_konly": "real",
    "merge_right_aligned_kivi_vonly": "real",
    # R-078 value-fix arms: the same replay
    "merge_right_aligned_kivi_full": "real",
    "merge_right_aligned_k4v8": "real",
    # Experiment 1 (R-094): replay of the saved children (a merge) or one prefill over their stream (the joint arms)
    "merge_right_aligned_nosink1": "real", "merge_right_aligned_nosink4": "real",
    "fanin_joint_concat": "real", "fanin_joint_ra": "real", "fanin_joint_sink4": "real", "fanin_joint_ra_nosink4": "real",
    "fanin_joint_ra_nosink1": "real", "fanin_joint_ctx": "real", "fanin_joint_ra_ctx": "real",
    # X4 delegation arm: a real session, the splice is longer (the child's prompt too)
    "real_prefix": "real",
    # N5a delegation arm: a real session, splice = the child's prompt region without its answer
    "real_context": "real",
    # ACL experiment C: a real session whose splice keeps the sinks (and the top-attended context) with the answer
    "real_sinks_only": "real",
    "real_top10_ctx": "real",
}
# Wave A pruned merges (R-064): replay of the saved children, then one aggregator turn. Same over-estimate as above.
FANIN_ARM_KINDS.update({f"merge_pruned{p}_{s}": "real" for p in (10, 20, 30, 100) for s in ("concat", "right_aligned")})
FANIN_ARM_KINDS.update({f"merge_random{p}_right_aligned": "real" for p in (10, 20, 30)})
CACHE_KINDS = ("real", "none", "wrong", "zeroed", "random")


def arm_kind(arm):
    """Which measured cost an arm uses: real, text, none, wrong, zeroed or random. Unknown arms raise."""
    if "@" in arm:
        return "text"
    if arm in FANIN_ARM_KINDS:
        return FANIN_ARM_KINDS[arm]
    if arm in CACHE_KINDS:
        return arm
    raise ValueError(f"arm {arm!r} has no cost kind: add it to FANIN_ARM_KINDS or CACHE_KINDS")


def arm_needs_donors(arm):
    """True for the arms that draw donor chains (wrong, at any relay, and the fan-in one-child-wrong arms)."""
    return "wrong" in arm


# ── one question ────────────────────────────────────────────────────────────────────────────────────────────────

def model_factor(model_key):
    return MODEL_PARAMS_B[model_key] / REFERENCE_PARAMS_B


def seconds_per_question(kind, layout, dataset, model_key, thinking, costs):
    """Seconds one question of this arm takes, on the 4090.

    chain and fanin: both make 3 generation calls per question (chain: Reasoner, Verifier, Finalizer; fan-in:
    child 0, child 1, aggregator; lakv/recursive_pipeline.py run), so they use the measured chain cost.
    delegation: one generation call costs a third of a chain question, times the calls of a session
    (DELEGATION_GENERATIONS). The root's own token loop may be slower than generate(); not measured.
    """
    if layout in ("chain", "fanin"):
        seconds = costs[kind]
    elif layout in ("delegation", "delegation_v2"):   # v2: same cost model (no random arm, n=100)
        seconds = costs["real"] / CHAIN_GENERATIONS * DELEGATION_GENERATIONS[kind]
    else:
        raise ValueError(f"unknown layout {layout!r}")
    seconds *= model_factor(model_key)
    if dataset == "longctx":
        seconds += LONGCTX_PREFILL_SECONDS * model_factor(model_key)
    if thinking:
        seconds *= THINKING["multiplier"]
    return seconds


# ── one cell ────────────────────────────────────────────────────────────────────────────────────────────────────

def cell_estimate(cell, matrix, costs, n=None):
    """Seconds for one cell: {'arms': {arm: seconds}, 'warmup', 'donor_build', 'total'} on its machine."""
    model_key = cell["model"]
    machine = matrix["models"][model_key]["machine"]
    thinking = bool(cell.get("overrides", {}).get("thinking"))
    n_questions = n if n is not None else cell["n"]

    def per_question(kind):
        seconds = seconds_per_question(kind, cell["layout"], cell["dataset"], model_key, thinking, costs)
        return seconds / MACHINE_SPEED[machine]

    arms = {}
    for arm in cell["arms"]:
        arms[arm] = per_question(arm_kind(arm)) * n_questions

    donor_build = 0.0
    if any(arm_needs_donors(arm) for arm in cell["arms"]):
        donor_build = DONOR_COUNT * per_question("real")   # once per cell: the arms of a cell share the pool
    warmup = costs["warmup_seconds"] * model_factor(model_key) / MACHINE_SPEED[machine]
    total = sum(arms.values()) + donor_build + warmup
    return {"arms": arms, "warmup": warmup, "donor_build": donor_build, "total": total}


# ── tuning and grids ────────────────────────────────────────────────────────────────────────────────────────────

def tuning_seconds(job, matrix, costs):
    """Tuning one model: every combination on the dev split, once for the text relay and once for the cache relay."""
    model_key = job["model"]
    machine = matrix["models"][model_key]["machine"]
    combos = FULL_TUNING_COMBOS if job["mode"] == "full" else LIGHT_TUNING_COMBOS
    per_question = (costs["text"] + costs["real"]) * model_factor(model_key) / MACHINE_SPEED[machine]
    warmup = costs["warmup_seconds"] * model_factor(model_key) / MACHINE_SPEED[machine]
    return combos * DEV_SIZE * per_question + warmup


def grid_combinations(grid_spec):
    """Every combination of the swept values, as a list of dicts."""
    combos = [{}]
    for name, values in grid_spec["grid"].items():
        combos = [dict(combo, **{name: value}) for combo in combos for value in values]
    return combos


def grid_kind(fixed, swept):
    """Cost kind of one grid point. A damaged real cache (frac_zeroed above 0) is costed as zeroed: the worst case."""
    arm = swept.get("arm", fixed.get("arm", "real"))
    if arm == "real" and swept.get("frac_zeroed", 0) > 0:
        return "zeroed"
    return arm_kind(arm)


def grid_estimate(grid_spec, model_key, machine, costs, n=None):
    """Seconds for one grid file. Its donor pool, if any arm is wrong, is built once for the whole grid."""
    fixed = grid_spec["fixed"]
    n_questions = n if n is not None else grid_spec.get("n", 300)
    seeds = len(grid_spec.get("seeds", [0]))
    thinking = bool(fixed.get("thinking"))
    layout = fixed.get("layout", "chain")
    dataset = fixed.get("dataset", "hotpotqa")

    def per_question(kind):
        seconds = seconds_per_question(kind, layout, dataset, model_key, thinking, costs)
        return seconds / MACHINE_SPEED[machine]

    seconds = 0.0
    needs_donors = False
    for swept in grid_combinations(grid_spec):
        kind = grid_kind(fixed, swept)
        seconds += per_question(kind) * n_questions * seeds
        needs_donors = needs_donors or kind == "wrong"
    if needs_donors:
        seconds += DONOR_COUNT * per_question("real")
    return seconds + costs["warmup_seconds"] * model_factor(model_key) / MACHINE_SPEED[machine]


def model_key_for_name(matrix, name):
    for key, model in matrix["models"].items():
        if model["name"] == name:
            return key
    raise ValueError(f"grid model {name!r} is not in the matrix")


# ── the whole plan ──────────────────────────────────────────────────────────────────────────────────────────────

def plan_items(matrix, costs, load_grid=None):
    """One entry per thing that takes GPU time: tuning jobs, cells, grids.

    Each entry: {'kind', 'id', 'machine', 'tier', 'hours', 'n', 'redo'}; redo(n) gives the hours at another n
    (None for tuning, whose size is fixed by the dev split)."""
    items = []
    for job in matrix["tuning"]:
        machine = matrix["models"][job["model"]]["machine"]
        hours = tuning_seconds(job, matrix, costs) / SECONDS_PER_HOUR
        items.append({"kind": "tuning", "id": f"tuning_{job['model']}", "machine": machine, "tier": "tuning",
                      "hours": hours, "n": DEV_SIZE, "redo": None, "source": job})
    for cell in matrix["cells"]:
        machine = matrix["models"][cell["model"]]["machine"]
        hours = cell_estimate(cell, matrix, costs)["total"] / SECONDS_PER_HOUR
        redo = (lambda n, cell=cell: cell_estimate(cell, matrix, costs, n=n)["total"] / SECONDS_PER_HOUR)
        items.append({"kind": "cell", "id": cell["id"], "machine": machine, "tier": cell["tier"],
                      "hours": hours, "n": cell["n"], "redo": redo, "source": cell})
    for grid in matrix.get("grids", []):
        spec = (load_grid or load_grid_file)(grid["file"])
        model_key = model_key_for_name(matrix, spec["fixed"]["model"])
        hours = grid_estimate(spec, model_key, grid["machine"], costs) / SECONDS_PER_HOUR
        redo = (lambda n, spec=spec, model_key=model_key, grid=grid:
                grid_estimate(spec, model_key, grid["machine"], costs, n=n) / SECONDS_PER_HOUR)
        items.append({"kind": "grid", "id": os.path.splitext(os.path.basename(grid["file"]))[0],
                      "machine": grid["machine"], "tier": grid["tier"], "hours": hours,
                      "n": spec.get("n", 300), "redo": redo, "source": grid})
    return items


def load_grid_file(path):
    with open(os.path.join(HERE, "..", path)) as f:
        return yaml.safe_load(f)


def machine_totals(items, machines):
    """{machine: {block: hours}} where a block is 'tuning', 'tier N' or 'grids'."""
    totals = {machine: {} for machine in machines}
    for item in items:
        block = "tuning" if item["kind"] == "tuning" else f"tier {item['tier']}"
        if item["kind"] == "grid":
            block += " grids"
        blocks = totals[item["machine"]]
        blocks[block] = blocks.get(block, 0.0) + item["hours"]
    return totals


# ── cut options ─────────────────────────────────────────────────────────────────────────────────────────────────
# Listed, never applied. Each is tried in this order, and the saved hours are counted on top of the earlier options.

SECONDARY_N = 200


def is_thinking(item):
    return item["kind"] == "cell" and bool(item["source"].get("overrides", {}).get("thinking"))


CUT_OPTIONS = [
    ("n=200 for tier 3 cells (long context, GSM8K, second delegation model)",
     lambda item: item["tier"] == 3 and item["kind"] == "cell" and item["n"] > SECONDARY_N, SECONDARY_N),
    ("n=200 for the Qwen3 thinking cells", lambda item: is_thinking(item) and item["n"] > SECONDARY_N, SECONDARY_N),
    ("n=200 for 2Wiki cells of the non-core models (Llama, Qwen3-4B, Qwen3-8B)",
     lambda item: (item["kind"] == "cell" and item["source"]["dataset"] == "2wiki"
                   and item["source"]["model"] in ("llama31", "qwen3_4b", "qwen3_8b")
                   and not is_thinking(item) and item["n"] > SECONDARY_N), SECONDARY_N),
    ("n=200 for the delegation cells",
     lambda item: item["kind"] == "cell" and item["source"]["layout"] == "delegation" and item["n"] > SECONDARY_N,
     SECONDARY_N),
    ("n=200 for the fan-in cells", lambda item: item["kind"] == "cell" and item["source"]["layout"] == "fanin"
     and item["n"] > SECONDARY_N, SECONDARY_N),
    ("n=200 for the C2 need grid", lambda item: item["kind"] == "grid" and item["id"].startswith("c2")
     and item["n"] > SECONDARY_N, SECONDARY_N),
    ("n=100 for the Qwen3 thinking cells (second cut of the same cells)",
     lambda item: is_thinking(item), 100),
]


def option_savings(items, option, machine):
    """Hours saved on one machine by one option, on top of whatever items already carry as their hours."""
    _label, matches, new_n = option
    saved = 0.0
    changed = {}
    for item in items:
        if item["machine"] != machine or item["redo"] is None or not matches(item):
            continue
        new_hours = item["redo"](new_n)
        if new_hours < item["hours"]:
            saved += item["hours"] - new_hours
            changed[item["id"]] = new_hours
    return saved, changed


def cut_plan(items, machine, budget_hours, options=None):
    """The options needed to fit the budget, in order. Returns {'total', 'steps', 'fits'}.

    Each step: {'label', 'saved', 'cells', 'total_after'}. Options that save nothing are skipped. A later option
    replaces the earlier hours of the same item rather than adding to them."""
    options = CUT_OPTIONS if options is None else options
    current = [dict(item) for item in items if item["machine"] == machine]
    total = sum(item["hours"] for item in current)
    steps = []
    for option in options:
        if total <= budget_hours:
            break
        saved, changed = option_savings(current, option, machine)
        if saved <= 0:
            continue
        for item in current:
            if item["id"] in changed:
                item["hours"] = changed[item["id"]]
        total -= saved
        steps.append({"label": option[0], "saved": saved, "cells": sorted(changed), "total_after": total})
    return {"total": sum(item["hours"] for item in items if item["machine"] == machine), "steps": steps,
            "fits": total <= budget_hours, "total_after_all": total}


# ── writing est_hours back ──────────────────────────────────────────────────────────────────────────────────────

def format_hours(hours):
    return f"{hours:.1f}".rstrip("0").rstrip(".")


def update_est_hours(text, items):
    """Replace est_hours on the matrix.yaml line of each item. Every other character is kept."""
    lines = text.splitlines(keepends=True)
    for item in items:
        anchor = line_anchor(item)
        matches = [i for i, line in enumerate(lines) if anchor in line and "est_hours" in line]
        if len(matches) != 1:
            raise ValueError(f"expected one est_hours line for {item['id']}, found {len(matches)}")
        i = matches[0]
        lines[i] = re.sub(r"est_hours: [0-9.]+", "est_hours: " + format_hours(item["hours"]), lines[i])
    return "".join(lines)


def line_anchor(item):
    """The text that finds an item's line in matrix.yaml."""
    if item["kind"] == "cell":
        return "{id: " + item["id"] + ","
    if item["kind"] == "grid":
        return item["source"]["file"]
    job = item["source"]
    return "{model: " + job["model"] + ", mode: " + job["mode"]


# ── printing ────────────────────────────────────────────────────────────────────────────────────────────────────

def print_assumptions(costs):
    print("Measured (4090, Qwen2.5-7B chain, HotpotQA, n=5): " + ", ".join(f"{k} {v}" for k, v in SMOKE_SECONDS.items()))
    print("Derived per chain question (s): " + ", ".join(
        f"{k} {costs[k]:.1f}" for k in ("real", "text", "none", "wrong", "zeroed", "random")))
    print(f"  warm-up {costs['warmup_seconds']:.0f} s per cell; donor build {DONOR_COUNT} x real chain per cell.")
    if costs["wrong_floor_applied"]:
        print(f"  wrong: the smoke total minus the donor build leaves {costs['wrong_derived']:.1f} s/question, below none "
              f"({costs['none']}). Not credible, so none's cost is used. Measure wrong with a larger smoke.")
    print("Assumed, not measured:")
    print("  real steady cost = real@text cost (smoke 'real' includes warm-up).")
    print("  fan-in = chain cost (3 generation calls both). Delegation = generation calls per session "
          + ", ".join(f"{k} {v:.1f}" for k, v in DELEGATION_GENERATIONS.items()) + " (pre-v2 runs) x chain/3.")
    print(f"  model speed in proportion to parameters {MODEL_PARAMS_B}; machine speed {MACHINE_SPEED} (B's GPU unknown).")
    print(f"  long context adds {LONGCTX_PREFILL_SECONDS} s/question of prefill; thinking multiplies a question by "
          f"{THINKING['multiplier']}.")
    print("  max_new_tokens of the frozen settings is not modelled; frac_zeroed > 0 in grids is costed as zeroed.")


def print_plan(matrix, items, budget_days):
    print(f"\n{'machine':<8}{'block':<18}{'hours':>9}")
    budget_hours = budget_days * 24
    for machine in sorted(matrix["machines"]):
        blocks = machine_totals(items, matrix["machines"])[machine]
        for block in sorted(blocks):
            print(f"{machine:<8}{block:<18}{blocks[block]:>9.1f}")
        total = sum(blocks.values())
        verdict = "fits" if total <= budget_hours else f"OVER by {total - budget_hours:.0f} h"
        print(f"{machine:<8}{'TOTAL':<18}{total:>9.1f}  ({total / 24:.1f} days; budget {budget_days} days = "
              f"{budget_hours:.0f} h: {verdict})")
        speed = break_even_speed(total, machine, budget_hours)
        print(f"{'':<8}fits the budget if this machine is at least {speed:.2f}x as fast as the 4090 "
              f"(assumed: {MACHINE_SPEED[machine]}x)\n")


def break_even_speed(total_hours, machine, budget_hours):
    """Speed (relative to the 4090) at which this machine's plan just fits the budget. Hours scale as 1/speed."""
    hours_at_4090_speed = total_hours * MACHINE_SPEED[machine]
    return hours_at_4090_speed / budget_hours


def print_items(items):
    print(f"{'id':<30}{'machine':<8}{'tier':<8}{'n':>5}{'hours':>9}")
    for item in sorted(items, key=lambda i: (i["machine"], str(i["tier"]), i["id"])):
        print(f"{item['id']:<30}{item['machine']:<8}{str(item['tier']):<8}{item['n']:>5}{item['hours']:>9.1f}")


def print_cut_options(items, machines, budget_days):
    budget_hours = budget_days * 24
    print("\nCut options (listed only, nothing is cut). Applied in order, each on top of the earlier ones:")
    for machine in sorted(machines):
        plan = cut_plan(items, machine, budget_hours)
        print(f"\nMachine {machine}: {plan['total']:.0f} h against {budget_hours:.0f} h")
        if plan["total"] <= budget_hours:
            print("  fits, no cut needed")
            continue
        for number, step in enumerate(plan["steps"], 1):
            print(f"  {number}. {step['label']}: saves {step['saved']:.0f} h -> {step['total_after']:.0f} h")
            print(f"     cells: {', '.join(step['cells'])}")
        if plan["fits"]:
            print(f"  fits after option {len(plan['steps'])}")
        else:
            print(f"  STILL OVER by {plan['total_after_all'] - budget_hours:.0f} h after every option above; "
                  "more has to go (whole cells or a model)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", default=os.path.join(HERE, "..", "configs", "matrix.yaml"))
    parser.add_argument("--budget_days", type=float, default=BUDGET_DAYS)
    parser.add_argument("--thinking_multiplier", type=float, default=THINKING["multiplier"])
    parser.add_argument("--machine_speed", action="append", default=[], metavar="MACHINE=SPEED",
                        help="speed relative to the 4090, e.g. B=0.5 (twice as slow). Can be repeated.")
    parser.add_argument("--write", action="store_true", help="write est_hours back into the matrix file")
    args = parser.parse_args()

    with open(args.matrix, newline="") as f:
        text = f.read()
    matrix = yaml.safe_load(text)

    THINKING["multiplier"] = args.thinking_multiplier
    for setting in args.machine_speed:
        machine, speed = setting.split("=")
        MACHINE_SPEED[machine] = float(speed)
    costs = chain_costs()
    print_assumptions(costs)
    items = plan_items(matrix, costs)
    print_items(items)
    print_plan(matrix, items, args.budget_days)
    print_cut_options(items, matrix["machines"], args.budget_days)

    if args.write:
        with open(args.matrix, "w", newline="") as f:
            f.write(update_est_hours(text, items))
        print(f"\nwrote est_hours into {args.matrix}")


if __name__ == "__main__":
    main()
