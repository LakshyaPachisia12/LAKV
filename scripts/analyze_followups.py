"""The pre-registered tests of R-071 (K = 4 with a 512-token child cap), R-072 (merge_reencode at K = 3/4) and R-073 (KIVI
ablation on Qwen3-8B). Reads finished cells; loads no model.

  python scripts/analyze_followups.py [--part 71|72|73|all] [--batch3-root C:\\...\\acl-batch3]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lakv.acl_io import outcomes, read_jsonl  # noqa: E402
from lakv.acl_stats import compare_paired, holm  # noqa: E402

BATCH3 = ROOT.parent / "acl-batch3"
TEXT_MARGIN = 0.08       # non-inferiority margin against real@text (the one R-058 used)
EQUIV_MARGIN = 0.05


def acc(d, qids):
    return 100 * np.mean([d[q] for q in qids])


def noninferior(cmp, margin=TEXT_MARGIN):
    """Lower end of the 95% CI of (A - B) above -margin."""
    return cmp.ci95[0] > -margin


def load(root, cell, arms):
    data = {a: outcomes(root, cell, a) for a in arms}
    missing = [a for a, v in data.items() if v is None]
    return data, missing


def limit_rate(root, cell, arm="real"):
    rows = read_jsonl(Path(root) / "results" / "matrix" / cell / (arm + ".jsonl")) or []
    if not rows:
        return None
    return 100 * np.mean([any(r.get(k) for k in ("hit_limit_agent0", "hit_limit_agent1", "hit_limit_agent2")) for r in rows])


def part71(root, batch3, seed):
    print("=" * 100 + "\nR-071: K = 4, child token cap 128 -> 512 (questions 0-99)")
    primary, cmps = {}, {}
    for model, ref_root in (("qwen3_8b", root), ("mistral", batch3)):
        cell, ref = f"ctrl512_fanin_k4_{model}_n100", f"p2_fanin_k4_{model}_n100"
        new, missing = load(root, cell, ("real", "merge_concat", "merge_right_aligned", "real@text"))
        old, missing_old = load(ref_root, ref, ("real", "merge_concat", "merge_right_aligned", "real@text"))
        if missing or missing_old:
            print(f"{model}: not complete (512 cell missing {missing}; 128 reference missing {missing_old})")
            continue
        qids = sorted(set.intersection(*[set(v) for v in list(new.values()) + list(old.values())]))
        print(f"\n{model}, n={len(qids)}   rows: arm, accuracy at 128 -> 512")
        for arm in new:
            print(f"  {arm:<22} {acc(old[arm], qids):5.1f} -> {acc(new[arm], qids):5.1f}")
        print(f"  share of questions where a child hit its cap: {limit_rate(ref_root, ref):.0f}% -> {limit_rate(root, cell):.0f}%")
        at128 = compare_paired(old["merge_right_aligned"], old["real@text"], seed=seed, qids=qids)
        at512 = compare_paired(new["merge_right_aligned"], new["real@text"], seed=seed, qids=qids)
        cmps[model] = (at128, at512)
        primary[model] = at512.p_mcnemar
        print("  [128] right_aligned vs real@text: " + at128.line("ra", "text") + f"  non-inferior(-8): {noninferior(at128)}")
        print("  [512] right_aligned vs real@text: " + at512.line("ra", "text") + f"  non-inferior(-8): {noninferior(at512)}  [PRIMARY]")
        print("  [desc] right_aligned 512 vs 128:   " + compare_paired(new["merge_right_aligned"], old["merge_right_aligned"],
                                                                      seed=seed, qids=qids).line("512", "128"))
        print("  [desc] real@text 512 vs 128:       " + compare_paired(new["real@text"], old["real@text"], seed=seed,
                                                                      qids=qids).line("512", "128"))
        print("  [desc] right_aligned vs concat 512: " + compare_paired(new["merge_right_aligned"], new["merge_concat"],
                                                                        seed=seed, qids=qids).line("ra", "concat"))
        same = [q for q in qids if new["merge_concat"][q] != new["real"][q]]
        print(f"  replay gate (merge_concat == real, 512): {'OK' if not same else 'FAIL on ' + str(same[:5])}")
    for model, (at128, at512) in cmps.items():
        if noninferior(at512):
            verdict = "shortfall vs text CLOSES at 512" if not noninferior(at128) else "was already within the margin at 128"
        else:
            verdict = "shortfall vs text PERSISTS at 512"
        print(f"{model}: {verdict}")
    if primary:
        print("Holm p over models (right_aligned vs real@text at 512):", {k: round(v, 4) for k, v in holm(primary).items()})


def part72(root, seed):
    print("=" * 100 + "\nR-072: merge_reencode at K = 3 and 4 (questions 0-99), vs the merges of the K cells")
    rows = {}
    for model, label in (("qwen25", "Qwen2.5-7B"), ("qwen3_8b", "Qwen3-8B")):
        for k in (3, 4):
            ref, cell = f"p2_fanin_k{k}_{model}_n100", f"reencode_k{k}_{model}_n100"
            base, miss_b = load(root, ref, ("real", "merge_concat", "merge_right_aligned", "real@text", "none"))
            new, miss_n = load(root, cell, ("merge_reencode",))
            if miss_b or miss_n:
                print(f"{label} K={k}: not complete (reference missing {miss_b}, reencode missing {miss_n})")
                continue
            qids = sorted(set.intersection(*[set(v) for v in list(base.values()) + list(new.values())]))
            data = {**base, **new}
            print(f"\n{label}, K={k}, n={len(qids)}")
            for arm in ("none", "real", "merge_concat", "merge_right_aligned", "merge_reencode", "real@text"):
                print(f"  {arm:<22} {acc(data[arm], qids):5.1f}")
            vs_ra = compare_paired(data["merge_reencode"], data["merge_right_aligned"], seed=seed, qids=qids)
            vs_text = compare_paired(data["merge_reencode"], data["real@text"], seed=seed, qids=qids)
            vs_real = compare_paired(data["merge_reencode"], data["real"], seed=seed, qids=qids)
            tag = "  [PRIMARY]" if (model, k) == ("qwen25", 4) else ""
            print("  reencode vs right_aligned: " + vs_ra.line("re", "ra") + tag)
            print("  reencode vs real@text:     " + vs_text.line("re", "text") + f"  non-inferior(-8): {noninferior(vs_text)}")
            print("  reencode vs real(concat):  " + vs_real.line("re", "real"))
            rows[(model, k)] = vs_ra
    if ("qwen25", 4) in rows:
        c = rows[("qwen25", 4)]
        verdict = "SUPPORTED (reencode beats right_aligned at K=4)" if c.diff > 0 and c.p_mcnemar < 0.05 else "NOT SHOWN"
        print(f"\nPrimary (Qwen2.5, K=4, reencode vs right_aligned): {verdict}")


def part73(root, seed):
    print("=" * 100 + "\nR-073: KIVI ablation, Qwen3-8B, right_aligned fan-in K = 2 (questions 0-299)")
    arms = ("merge_right_aligned", "merge_right_aligned_kivi")
    base, miss_b = load(root, "kivi_fanin_qwen3_8b_n300", arms)
    new, miss_n = load(root, "kivi_ablate_qwen3_8b_n300",
                       ("merge_right_aligned_int8", "merge_right_aligned_kivi_konly", "merge_right_aligned_kivi_vonly"))
    if miss_b or miss_n:
        print(f"not complete (kivi cell missing {miss_b}; ablation cell missing {miss_n})")
        return
    data = {**base, **new}
    qids = sorted(set.intersection(*[set(v) for v in data.values()]))
    print(f"n={len(qids)}")
    for arm in ("merge_right_aligned", "merge_right_aligned_int8", "merge_right_aligned_kivi_konly",
                "merge_right_aligned_kivi_vonly", "merge_right_aligned_kivi"):
        print(f"  {arm:<34} {acc(data[arm], qids):5.1f}")
    cmps = {a: compare_paired(data[a], data["merge_right_aligned"], seed=seed, qids=qids)
            for a in ("merge_right_aligned_int8", "merge_right_aligned_kivi_konly", "merge_right_aligned_kivi_vonly")}
    for a, c in cmps.items():
        tag = "  [PRIMARY]" if a.endswith("int8") else ""
        print(f"  {a} vs bf16: " + c.line(a.replace("merge_right_aligned_", ""), "bf16", margin=EQUIV_MARGIN) + tag)
    int8 = cmps["merge_right_aligned_int8"]
    print("Primary: int8 " + ("EQUIVALENT to bf16 within 5 points (the cost is a 4-bit effect)" if int8.equivalent(EQUIV_MARGIN)
                              else "NOT shown equivalent to bf16"))
    k, v = cmps["merge_right_aligned_kivi_konly"], cmps["merge_right_aligned_kivi_vonly"]
    k_bad, v_bad = k.p_mcnemar < 0.05 and k.diff < 0, v.p_mcnemar < 0.05 and v.diff < 0
    where = ("keys" if k_bad and v.equivalent(EQUIV_MARGIN) else "values" if v_bad and k.equivalent(EQUIV_MARGIN)
             else "both halves" if k_bad and v_bad else "NOT localized")
    print(f"Localization of the 4-bit cost: {where}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", default="all", choices=["71", "72", "73", "all"])
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--batch3-root", default=str(BATCH3))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.part in ("71", "all"):
        part71(a.root, a.batch3_root, a.seed)
    if a.part in ("72", "all"):
        part72(a.root, a.seed)
    if a.part in ("73", "all"):
        part73(a.root, a.seed)


if __name__ == "__main__":
    main()
