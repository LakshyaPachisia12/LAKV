"""The pre-registered tests of R-077 (merge_reencode on 300 new questions and on Mistral), R-080 (the same on Qwen3-8B), R-078 (KIVI value fixes) and the
R-079 correction (question 27 rerun with the two-child loader fix). Reads finished cells and per-question logs; loads no
model.

  python scripts/analyze_followups2.py [--part 77|78|79|80|tokens|all]

Roots: this worktree (R-077 cells, R-078 cells, fix2c_* cells, kivi_fanin_*), LAKV_wt\\acl-next (Wave A K = 4 cell on
questions 100-399, the arms R-077 pairs against) and LAKV_wt\\acl-batch3 (the Mistral K = 3/4 cells).
"""
import argparse
import glob
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_followups as af  # noqa: E402
from lakv.acl_io import outcomes  # noqa: E402
from lakv.acl_stats import compare_paired  # noqa: E402

NEXT = ROOT.parent / "acl-next"
BATCH3 = ROOT.parent / "acl-batch3"
EQUIV = 0.05
WAVEA = "wavea_confirm_p20_k4_qwen25"
TWO_CHILD_QIDS_WAVEA = (239, 276)    # two-child questions inside 100-399; acl-next's merge rows there carry the bug
FIX_QID = 27

# reported cell -> its fix cell (question 27 rerun with the fixed loader). The root of the reported cell is given by
# FIX_ROOTS; every fix cell is in this worktree.
FIX_CELLS = {
    "p2_fanin_k3_qwen25_n100": "fix2c_k3_qwen25", "p2_fanin_k4_qwen25_n100": "fix2c_k4_qwen25",
    "p2_fanin_k3_qwen3_8b_n100": "fix2c_k3_qwen3_8b", "p2_fanin_k4_qwen3_8b_n100": "fix2c_k4_qwen3_8b",
    "reencode_k3_qwen25_n100": "fix2c_k3_qwen25", "reencode_k4_qwen25_n100": "fix2c_k4_qwen25",
    "reencode_k3_qwen3_8b_n100": "fix2c_k3_qwen3_8b", "reencode_k4_qwen3_8b_n100": "fix2c_k4_qwen3_8b",
    "p2_fanin_k3_mistral_n100": "fix2c_k3_mistral", "p2_fanin_k4_mistral_n100": "fix2c_k4_mistral",
    "ctrl512_fanin_k4_qwen3_8b_n100": "fix2c_ctrl512_k4_qwen3_8b", "ctrl512_fanin_k4_mistral_n100": "fix2c_ctrl512_k4_mistral",
}
MERGE_ARMS = ("merge_concat", "merge_right_aligned", "merge_reencode")


def acc(d, qids):
    return af.acc(d, qids)


def fixed_outcome(cell, arm):
    """The fix cell's outcome for question 27, or None if this cell/arm has no fix (yet)."""
    fix = FIX_CELLS.get(cell)
    if fix is None or arm not in MERGE_ARMS:
        return None
    d = outcomes(ROOT, fix, arm)
    return None if not d else d.get(FIX_QID)


def patched(load):
    """Wrap analyze_followups.load so that every merge arm of a reported K >= 3 cell uses the fixed question-27 row."""
    def inner(root, cell, arms):
        data, missing = load(root, cell, arms)
        for arm, d in data.items():
            if d is None or FIX_QID not in d:
                continue
            new = fixed_outcome(cell, arm)
            if new is None and cell in FIX_CELLS and arm in MERGE_ARMS:
                missing.append(f"{arm} (fix cell {FIX_CELLS[cell]} not run)")
            elif new is not None:
                d[FIX_QID] = new
        return data, missing
    return inner


# ---- R-079: the correction ---------------------------------------------------------------------------------------

def part79(seed):
    print("=" * 100 + "\nR-079: question 27 rerun with the two-child loader fix (every merge arm of the reported K >= 3 cells)")
    flips = 0
    for cell, fix in FIX_CELLS.items():
        root = BATCH3 if cell.startswith("p2_fanin_k") and "mistral" in cell else ROOT
        for arm in MERGE_ARMS:
            old = outcomes(root, cell, arm)
            if old is None or FIX_QID not in old:
                continue
            new = fixed_outcome(cell, arm)
            state = "fix not run" if new is None else ("same" if new == old[FIX_QID] else "CHANGED")
            flips += state == "CHANGED"
            print(f"  {cell:<34} {arm:<22} old {old[FIX_QID]}  fixed {new}  {state}")
    real_gate = []
    for fix in sorted(set(FIX_CELLS.values())):
        concat, ref_cell = outcomes(ROOT, fix, "merge_concat"), None
        for cell, f in FIX_CELLS.items():
            if f == fix and not cell.startswith("reencode"):
                ref_cell = cell
        root = BATCH3 if ref_cell and "mistral" in ref_cell and ref_cell.startswith("p2_") else ROOT
        real = outcomes(root, ref_cell, "real") if ref_cell else None
        if concat and real and FIX_QID in concat:
            real_gate.append((fix, concat[FIX_QID] == real.get(FIX_QID)))
    print(f"  outcomes changed by the fix: {flips}")
    print("  replay gate on question 27 (fixed merge_concat == real): "
          + ", ".join(f"{f} {'OK' if ok else 'FAIL'}" for f, ok in real_gate))
    print("\nR-074 and R-075 recomputed with the fixed question-27 rows:")
    original = af.load
    af.load = patched(original)
    try:
        af.part71(str(ROOT), str(BATCH3), seed)
        af.part72(str(ROOT), seed)
    finally:
        af.load = original


# ---- R-077: merge_reencode replication -----------------------------------------------------------------------------

def part77(seed):
    print("=" * 100 + "\nR-077 primary set: Qwen2.5, K = 4, questions 100-399 (merge_reencode vs Wave A's arms)")
    new, miss_n = af.load(str(ROOT), "reencode_k4_qwen25_q100_n300", ("merge_reencode", "merge_concat"))
    base, miss_b = af.load(str(NEXT), WAVEA, ("real", "merge_concat", "merge_right_aligned", "real@text", "none"))
    if miss_n or miss_b:
        print(f"not complete (reencode cell missing {miss_n}; Wave A cell missing {miss_b})")
    else:
        qids = sorted(set.intersection(*[set(v) for v in list(new.values()) + list(base.values())]))
        print(f"n={len(qids)}")
        for arm, d in (("none", base["none"]), ("real", base["real"]), ("right_aligned", base["merge_right_aligned"]),
                       ("reencode", new["merge_reencode"]), ("text", base["real@text"])):
            print(f"  {arm:<14} {acc(d, qids):5.1f}")
        gate = [q for q in qids if new["merge_concat"][q] != base["real"][q]]
        print(f"  replay gate (fixed merge_concat == Wave A real on every question): {'OK' if not gate else 'FAIL on ' + str(gate[:10])}")
        vs_ra = compare_paired(new["merge_reencode"], base["merge_right_aligned"], seed=seed, qids=qids)
        vs_text = compare_paired(new["merge_reencode"], base["real@text"], seed=seed, qids=qids)
        print("  [PRIMARY A] reencode vs right_aligned: " + vs_ra.line("re", "ra"))
        print("  [PRIMARY B] reencode vs real@text:     " + vs_text.line("re", "text", margin=EQUIV))
        clean = [q for q in qids if q not in TWO_CHILD_QIDS_WAVEA]
        print(f"  [sensitivity, without the two-child questions {TWO_CHILD_QIDS_WAVEA}] reencode vs right_aligned: "
              + compare_paired(new["merge_reencode"], base["merge_right_aligned"], seed=seed, qids=clean).line("re", "ra"))
        print("  [desc] reencode vs real(concat): " + compare_paired(new["merge_reencode"], base["real"], seed=seed,
                                                                      qids=qids).line("re", "real"))
        print(f"Primary A: {'SUPPORTED' if vs_ra.diff > 0 and vs_ra.p_mcnemar < 0.05 else 'NOT SHOWN'} "
              f"(reencode beats right_aligned at K=4 on new questions)")
        print(f"Primary B: {'EQUIVALENT' if vs_text.equivalent(EQUIV) else 'NOT shown equivalent'} to text within 5 points")
        if gate:
            print("WARNING: the replay gate failed, so the replayed children are not the ones Wave A's arms saw. Do not "
                  "interpret the primaries until this is explained.")

    print("\nR-077 descriptive: Mistral, K = 3/4, questions 0-99 (merge arms use the fixed question-27 rows)")
    load = patched(af.load)
    for k in (3, 4):
        new, miss_n = af.load(str(ROOT), f"reencode_k{k}_mistral_n100", ("merge_reencode", "merge_concat"))
        base, miss_b = load(str(BATCH3), f"p2_fanin_k{k}_mistral_n100",
                            ("real", "merge_concat", "merge_right_aligned", "real@text", "none"))
        if miss_n or miss_b:
            print(f"  K={k}: not complete (reencode cell missing {miss_n}; batch3 cell missing {miss_b})")
            continue
        qids = sorted(set.intersection(*[set(v) for v in list(new.values()) + list(base.values())]))
        print(f"  K={k}, n={len(qids)}: " + "  ".join(
            f"{a} {acc(d, qids):.1f}" for a, d in (("none", base["none"]), ("real", base["real"]),
                                                   ("ra", base["merge_right_aligned"]), ("reencode", new["merge_reencode"]),
                                                   ("text", base["real@text"]))))
        gate = [q for q in qids if new["merge_concat"][q] != base["real"][q]]
        print(f"    replay gate: {'OK' if not gate else 'FAIL on ' + str(gate[:10])}")
        print("    reencode vs right_aligned: " + compare_paired(new["merge_reencode"], base["merge_right_aligned"], seed=seed,
                                                                 qids=qids).line("re", "ra"))
        print("    reencode vs real@text:     " + compare_paired(new["merge_reencode"], base["real@text"], seed=seed,
                                                                 qids=qids).line("re", "text", margin=EQUIV))


# ---- R-080: the same replication on Qwen3-8B (new children, questions 100-399) ----------------------------------------

Q3_CELL = "p2_fanin_k4_qwen3_8b_q100_n300"


def part80(seed):
    print("=" * 100 + "\nR-080: Qwen3-8B, K = 4, questions 100-399 (new children; same questions as R-077's Qwen2.5 cell)")
    data, missing = af.load(str(ROOT), Q3_CELL, ("real", "merge_concat", "merge_right_aligned", "merge_reencode", "real@text"))
    if missing:
        print(f"not complete (missing {missing})")
        return
    qids = sorted(set.intersection(*[set(v) for v in data.values()]))
    print(f"n={len(qids)}")
    for arm in ("real", "merge_concat", "merge_right_aligned", "merge_reencode", "real@text"):
        print(f"  {arm:<22} {acc(data[arm], qids):5.1f}")
    print(f"  share of questions where a child hit its cap: {af.limit_rate(str(ROOT), Q3_CELL):.0f}%")
    gate = [q for q in qids if data["merge_concat"][q] != data["real"][q]]
    print(f"  replay gate (merge_concat == real): {'OK' if not gate else 'FAIL on ' + str(gate[:10])}")
    vs_ra = compare_paired(data["merge_reencode"], data["merge_right_aligned"], seed=seed, qids=qids)
    vs_text = compare_paired(data["merge_reencode"], data["real@text"], seed=seed, qids=qids)
    print("  [PRIMARY A] reencode vs right_aligned: " + vs_ra.line("re", "ra"))
    print("  [PRIMARY B] reencode vs real@text:     " + vs_text.line("re", "text", margin=EQUIV))
    print("  [desc] right_aligned vs real@text:     " + compare_paired(data["merge_right_aligned"], data["real@text"], seed=seed,
                                                                      qids=qids).line("ra", "text"))
    print("  [desc] right_aligned vs concat:        " + compare_paired(data["merge_right_aligned"], data["merge_concat"],
                                                                      seed=seed, qids=qids).line("ra", "concat"))
    print(f"Primary A: {'SUPPORTED' if vs_ra.diff > 0 and vs_ra.p_mcnemar < 0.05 else 'NOT SHOWN'}; "
          f"Primary B: {'EQUIVALENT' if vs_text.equivalent(EQUIV) else 'NOT shown equivalent'} to text within 5 points")
    if gate:
        print("WARNING: the replay gate failed; do not interpret the primaries until this is explained.")
    # Holm over the two models' Primary A (R-077 Qwen2.5 and R-080 Qwen3-8B), as pre-registered in R-080
    new, miss_n = af.load(str(ROOT), "reencode_k4_qwen25_q100_n300", ("merge_reencode",))
    base, miss_b = af.load(str(NEXT), WAVEA, ("merge_right_aligned",))
    if not miss_n and not miss_b:
        q25 = sorted(set(new["merge_reencode"]) & set(base["merge_right_aligned"]))
        p25 = compare_paired(new["merge_reencode"], base["merge_right_aligned"], seed=seed, qids=q25).p_mcnemar
        print("Holm over models, Primary A:", {k: round(v, 4) for k, v in af.holm({"qwen25": p25, "qwen3_8b": vs_ra.p_mcnemar}).items()})


# ---- R-078: KIVI value fixes ---------------------------------------------------------------------------------------

def compression_ratio(model_dir_glob, arm):
    """Mean original/compressed bytes of one merge arm, from the per-question logs of this worktree."""
    ratios = []
    for path in glob.glob(str(ROOT / "logs" / "run_condition" / model_dir_glob / f"hotpotqa_fanin_cache_{arm}_*_seed0.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                for log in row.get("audit_logs") or []:
                    if log.get("compressed_bytes"):
                        ratios.append(log["original_bytes"] / log["compressed_bytes"])
    return statistics.mean(ratios) if ratios else None


def part78(seed):
    print("=" * 100 + "\nR-078: KIVI value fixes, right_aligned fan-in K = 2 (questions 0-299)")
    for model, folder in (("qwen3_8b", "Qwen3-8B_*"), ("qwen25", "Qwen2.5-7B-Instruct_*")):
        base, miss_b = af.load(str(ROOT), f"kivi_fanin_{model}_n300", ("merge_right_aligned", "merge_right_aligned_kivi"))
        new, miss_n = af.load(str(ROOT), f"kivi_vfix_{model}_n300",
                              ("merge_right_aligned_kivi_full", "merge_right_aligned_k4v8"))
        extra = {}
        if model == "qwen3_8b":
            extra, _ = af.load(str(ROOT), "kivi_ablate_qwen3_8b_n300", ("merge_right_aligned_kivi_konly",))
        if miss_b or miss_n:
            print(f"{model}: not complete (kivi cell missing {miss_b}; vfix cell missing {miss_n})")
            continue
        data = {**base, **new, **{k: v for k, v in extra.items() if v is not None}}
        qids = sorted(set.intersection(*[set(v) for v in data.values()]))
        tag = "PRIMARY" if model == "qwen3_8b" else "descriptive"
        print(f"\n{model}, n={len(qids)}")
        for arm in data:
            ratio = compression_ratio(folder, arm) if arm != "merge_right_aligned" else 1.0
            print(f"  {arm:<34} {acc(data[arm], qids):5.1f}   compression {ratio if ratio is None else round(ratio, 2)}x")
        for arm in ("merge_right_aligned_k4v8", "merge_right_aligned_kivi_full"):
            c = compare_paired(data[arm], data["merge_right_aligned"], seed=seed, qids=qids)
            label = f"[{tag}]" if arm.endswith("k4v8") else "[secondary]"
            print(f"  {label} {arm} vs bf16: " + c.line(arm.replace("merge_right_aligned_", ""), "bf16", margin=EQUIV))
        c = compare_paired(data["merge_right_aligned_kivi_full"], data["merge_right_aligned_kivi"], seed=seed, qids=qids)
        print("  [desc] kivi_full vs kivi (V per token vs per head): " + c.line("full", "kivi"))
        if model == "qwen3_8b":
            k4v8 = compare_paired(data["merge_right_aligned_k4v8"], data["merge_right_aligned"], seed=seed, qids=qids)
            print("Primary: k4v8 " + ("EQUIVALENT to bf16 within 5 points" if k4v8.equivalent(EQUIV)
                                      else "NOT shown equivalent to bf16"))


# ---- token cost of merge_reencode ----------------------------------------------------------------------------------

def tokens():
    print("=" * 100 + "\nAggregator tokens per question (from the per-question logs; questions of each log's cell)")
    for model, tag in (("Qwen2.5-7B-Instruct_*", "b1_explicit_tok448"), ("Qwen3-8B_*", "b1_tok128"),
                       ("Mistral-7B-Instruct-v0.3_*", "b1_tok128")):
        for k in ("k3", "k4"):
            line = []
            for arm, name in (("cache_merge_right_aligned", "ra"), ("cache_merge_reencode", "reencode"), ("text_real", "text")):
                files = glob.glob(str(ROOT / "logs" / "run_condition" / model / f"hotpotqa_fanin_{arm}_{tag}_{k}_seed0.jsonl"))
                if not files:
                    files = glob.glob(str(BATCH3 / "logs" / "run_condition" / model / f"hotpotqa_fanin_{arm}_{tag}_{k}_seed0.jsonl"))
                rows = {}
                for path in files:
                    with open(path, encoding="utf-8") as f:
                        for row in map(json.loads, f):
                            if row.get("skip_reason") is None and row.get("agents"):
                                rows[row["qid"]] = row
                if not rows:
                    continue
                agg = [r["agents"][-1] for r in rows.values()]
                fresh = statistics.mean(len(a["prompt_ids"]) for a in agg)
                relayed = statistics.mean(a.get("relayed_cache_len") or 0 for a in agg)
                line.append(f"{name}: fresh {fresh:.0f}, relayed {relayed:.0f} (n {len(rows)})")
            if line:
                print(f"  {model.split('_')[0]} {k}: " + " | ".join(line))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", default="all", choices=["77", "78", "79", "80", "tokens", "all"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.part in ("79", "all"):
        part79(a.seed)
    if a.part in ("77", "all"):
        part77(a.seed)
    if a.part in ("80", "all"):
        part80(a.seed)
    if a.part in ("78", "all"):
        part78(a.seed)
    if a.part in ("tokens", "all"):
        tokens()


if __name__ == "__main__":
    main()
