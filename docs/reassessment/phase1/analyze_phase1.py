"""Phase 1 pilot / confirmatory analysis (2026-11-25 reassessment).

Reads one run directory written by run.py (experiment_results.json +
audit_design.json) and does three things, in this order:

  1. INTEGRITY CHECKS (exit code 2 if any fails). Positions, lengths, zero
     tails, donor identity across conditions, upstream determinism, and the
     decode-path control. A failed check means the numbers below are not
     interpretable; fix the cause before reading them.
  2. PRESPECIFIED CONTRASTS within each setting (passages / nopass /
     neutral / neutral_nopass). Estimate = risk difference in EM. Primary CI:
     two-way (item x donor) pigeonhole bootstrap, which accounts for item and
     donor variability. p: item-level sign-flip permutation test on per-item
     differences (donor replicates averaged within item). Per-replicate
     exact McNemar reported as a sensitivity check. Equivalence (TOST): 90%
     bootstrap CI inside +-margin.
  3. VARIANCE SUMMARIES for power_sim.py (per-arm accuracy, item-level
     concordance between arms, within-item agreement across donors).

Pilot (n=20) output is DESCRIPTIVE. Do not report pilot p-values as findings.

Usage (from repo root):
    python docs/reassessment/phase1/analyze_phase1.py results/phase1_pilot/run_<ts> [--margin 0.10]
"""
import argparse
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from lakv.evaluator import parse_config_variants  # noqa: E402
from lakv.anchor_table import question_key  # noqa: E402

CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")


def garbage_flag(text):
    """Heuristic corruption signature (descriptive only, never used to filter):
    CJK characters, a word repeated >= 8 times in a row, or a final answer
    longer than 600 characters (the Finalizer is asked for one line)."""
    if text is None:
        return True
    if CJK.search(text):
        return True
    words = text.split()
    run = 1
    for a, b in zip(words, words[1:]):
        run = run + 1 if a == b else 1
        if run >= 8:
            return True
    return len(text) > 600


def setting_of(p):
    return ("neutral_" if p["neutral"] else "") + ("nopass" if p["nopass"] else "passages")


def arm_of(cfg, p):
    kind = "text" if p["base"] in ("text_agent", "text_transcript") else "kv"
    return f"{kind}:{p['audit_mode']}"


# ─── loading ──────────────────────────────────────────────────────────────────

def load(run_dir):
    run_dir = Path(run_dir)
    f = run_dir / "experiment_results.json"
    if not f.exists():
        f = run_dir / "experiment_results.partial.json"
    R = json.load(open(f))
    R = R.get("results", R)
    design = json.load(open(run_dir / "audit_design.json"))
    return R, design


def organise(R):
    """{setting: {arm: {replicate: {idx: record}}}} plus per-config lookup."""
    data = defaultdict(lambda: defaultdict(dict))
    for cfg, v in R.items():
        if not isinstance(v, dict) or "per_sample" not in v:
            continue
        p = parse_config_variants(cfg)
        data[setting_of(p)][arm_of(cfg, p)][p["replicate"]] = {x["idx"]: x for x in v["per_sample"]}
    return data


# ─── integrity checks ─────────────────────────────────────────────────────────

class Checks:
    def __init__(self):
        self.failures, self.notes = [], []

    def fail(self, msg):
        self.failures.append(msg)

    def note(self, msg):
        self.notes.append(msg)


def final_hop(x):
    hl = x.get("hop_logs") or []
    return hl[-1] if hl else None


def run_checks(data, design):
    C = Checks()
    params = design["params"]
    pad, gap = params.get("audit_pad_len"), params.get("audit_gap_len")
    sched = design.get("donor_schedules") or {}
    for setting, arms in data.items():
        # same items everywhere
        idx_sets = {(a, r): set(recs) for a, reps in arms.items() for r, recs in reps.items()}
        all_idx = set.union(*idx_sets.values())
        for k, s in idx_sets.items():
            if s != all_idx:
                C.fail(f"[{setting}] {k} covers {len(s)} of {len(all_idx)} items")
        real = arms.get("kv:none", {}).get(0, {})
        for arm, reps in arms.items():
            for r, recs in reps.items():
                for idx, x in recs.items():
                    if x.get("oom_skipped"):
                        C.fail(f"[{setting}] {arm} r{r} idx{idx} OOM-skipped")
                        continue
                    h = final_hop(x)
                    mode = arm.split(":")[1]
                    # donor identity: every donor log equals the schedule entry
                    donors = [l.get("donor_key") for l in x.get("audit_logs", []) if l.get("donor_key")]
                    if mode in ("mismatched", "mismatched_natural"):
                        if sched:
                            want = sched[str(r)][question_key(x["question"])]
                            if not donors or any(d != want for d in donors):
                                C.fail(f"[{setting}] {arm} r{r} idx{idx}: donors {donors} != schedule {want}")
                        else:
                            C.note(f"[{setting}] {arm}: legacy rng donors (no schedule)")
                    if not arm.startswith("kv:") or h is None:
                        continue
                    # upstream determinism: the real final-hop length must match the real arm
                    if real and idx in real and h.get("real_len") is not None and mode != "dropped":
                        rh = final_hop(real[idx])
                        if rh and rh["injected_len"] != h["real_len"]:
                            C.fail(f"[{setting}] {arm} r{r} idx{idx}: upstream cache {h['real_len']} != real arm "
                                   f"{rh['injected_len']} (hops 0-1 not deterministic?)")
                    # positions and lengths per mode
                    exp = None
                    if mode == "none":
                        exp = (h["real_len"], h["real_len"], 0)
                    elif mode == "real_zero_tail":
                        exp = (h["real_len"] + pad, h["real_len"] + pad, 0)
                    elif mode == "real_pos_gap":
                        exp = (h["real_len"], h["real_len"] + gap, gap)
                    elif mode == "real_manual_decode":
                        exp = (h["real_len"], h["real_len"], 0)
                    elif mode == "mismatched_natural":
                        exp = (h["donor_len"], h["donor_len"], 0)
                        if h.get("resize_op") != "none":
                            C.fail(f"[{setting}] {arm} idx{idx}: natural donor was resized")
                    elif mode == "mismatched":
                        exp = (h["real_len"], h["real_len"], 0)
                    if exp is not None:
                        got = (h["injected_len"], h["position_start"], h.get("position_offset", 0))
                        if got != exp:
                            C.fail(f"[{setting}] {arm} r{r} idx{idx}: (injected, pos_start, offset)={got} expected {exp}")
                    want_path = {"real_pos_gap": "manual_loop", "real_manual_decode": "manual_loop"}.get(mode)
                    if want_path and h.get("decode_path") != want_path:
                        C.fail(f"[{setting}] {arm} idx{idx}: decode_path {h.get('decode_path')} != {want_path}")
                    if mode == "dropped" and (h.get("injected") or h.get("position_start") != 0):
                        C.fail(f"[{setting}] {arm} idx{idx}: dropped arm injected a cache")
        # decode-path control
        man = arms.get("kv:real_manual_decode", {}).get(0)
        if real and man:
            same = sum(real[i]["raw_answer"] == man[i]["raw_answer"] for i in real if i in man)
            msg = f"[{setting}] real_manual_decode raw_answer identical to real on {same}/{len(real)}"
            (C.note if same == len(real) else C.fail)(msg + ("" if same == len(real) else
                                                             " -> pos_gap must be compared with real_manual_decode, not real"))
    return C


# ─── statistics ───────────────────────────────────────────────────────────────

def outcome_table(arms, arm, metric="correct"):
    """{idx: [(donor_key_or_None, y), ...]} over replicates."""
    out = defaultdict(list)
    for r, recs in sorted(arms[arm].items()):
        for idx, x in recs.items():
            d = None
            for l in x.get("audit_logs", []):
                if l.get("donor_key"):
                    d = l["donor_key"]
            y = x.get(metric)
            y = float(bool(y)) if metric == "correct" else float(y or 0.0)
            out[idx].append((d, y))
    return out


def item_means(tab):
    return {i: sum(y for _, y in v) / len(v) for i, v in tab.items()}


def two_way_bootstrap(tx, ty, B=4000, seed=0, level=0.95):
    """Pigeonhole bootstrap (Owen 2007): items and donors resampled
    independently; each observation weighted by (item count) x (donor count).
    Arms without donors get donor weight 1."""
    rng = random.Random(seed)
    items = sorted(set(tx) & set(ty))
    donors = sorted({d for t in (tx, ty) for i in items for d, _ in t[i] if d is not None})

    def wmean(t, wi, wd):
        num = den = 0.0
        for i in items:
            for d, y in t[i]:
                w = wi[i] * (wd[d] if d is not None else 1.0)
                num += w * y
                den += w
        return num / den if den else float("nan")

    ests = []
    for _ in range(B):
        wi = defaultdict(float)
        for _ in items:
            wi[rng.choice(items)] += 1
        wd = defaultdict(float)
        for _ in donors:
            wd[rng.choice(donors)] += 1
        e = wmean(tx, wi, wd) - wmean(ty, wi, wd)
        if not math.isnan(e):
            ests.append(e)
    ests.sort()
    lo = ests[int((1 - level) / 2 * len(ests))]
    hi = ests[int((1 + level) / 2 * len(ests)) - 1]
    return lo, hi


def sign_flip_p(diffs, n_perm=20000, seed=0):
    rng = random.Random(seed)
    obs = abs(sum(diffs))
    if obs == 0:
        return 1.0
    hits = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs)
        hits += abs(s) >= obs - 1e-12
    return (hits + 1) / (n_perm + 1)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def contrast(arms, x, y, margin):
    tx, ty = outcome_table(arms, x), outcome_table(arms, y)
    items = sorted(set(tx) & set(ty))
    mx, my = item_means(tx), item_means(ty)
    diffs = [mx[i] - my[i] for i in items]
    est = sum(diffs) / len(diffs)
    lo, hi = two_way_bootstrap(tx, ty)
    lo90, hi90 = two_way_bootstrap(tx, ty, level=0.90, seed=1)
    reps = []
    for r in sorted(set(arms[x]) | set(arms[y])):
        rx, ry = arms[x].get(r) or arms[x][0], arms[y].get(r) or arms[y][0]
        b = sum(bool(rx[i]["correct"]) and not bool(ry[i]["correct"]) for i in items)
        c = sum(not bool(rx[i]["correct"]) and bool(ry[i]["correct"]) for i in items)
        reps.append({"replicate": r, "x_only": b, "y_only": c, "mcnemar_p": mcnemar_exact(b, c)})
    return {"x": x, "y": y, "n_items": len(items), "acc_x": sum(mx.values()) / len(mx),
            "acc_y": sum(my.values()) / len(my), "diff": est, "ci95": [lo, hi], "ci90": [lo90, hi90],
            "sign_flip_p": sign_flip_p(diffs), "equivalent_within_margin": (-margin < lo90 and hi90 < margin),
            "per_replicate": reps}


# Prespecified contrasts (x minus y). See PHASE1_PILOT_SPEC.md section 4.
CONTRASTS = [
    ("C1 clean wrong cache vs no cache", "kv:mismatched_natural", "kv:dropped"),
    ("C2 resize artifact (same donors)", "kv:mismatched", "kv:mismatched_natural"),
    ("C3 zero slots on real cache", "kv:real_zero_tail", "kv:none"),
    ("C4 position gap (same decode path)", "kv:real_pos_gap", "kv:real_manual_decode"),
    ("C5 decode-path control", "kv:real_manual_decode", "kv:none"),
    ("C6 content specificity", "kv:none", "kv:mismatched_natural"),
    ("C8 cache utility (real vs none)", "kv:none", "kv:dropped"),
    ("T1 wrong text vs no text", "text:mismatched", "text:dropped"),
    ("T2 real text vs no text", "text:none", "text:dropped"),
]


def did(arms, margin):
    """C7: (KV natural - KV dropped) - (text mismatched - text dropped), same donors."""
    need = ["kv:mismatched_natural", "kv:dropped", "text:mismatched", "text:dropped"]
    if not all(a in arms for a in need):
        return None
    t = {a: item_means(outcome_table(arms, a)) for a in need}
    items = sorted(set.intersection(*(set(v) for v in t.values())))
    d = [(t[need[0]][i] - t[need[1]][i]) - (t[need[2]][i] - t[need[3]][i]) for i in items]
    rng = random.Random(2)
    boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(4000))
    return {"diff_in_diff": sum(d) / len(d), "ci95_item_bootstrap": [boots[100], boots[3899]],
            "sign_flip_p": sign_flip_p(d), "n_items": len(items),
            "note": "positive = wrong KV hurts LESS than wrong text relative to each channel's own no-relay arm"}


def variance_summary(arms):
    out = {}
    for arm, reps in arms.items():
        t = outcome_table(arms, arm)
        acc = sum(item_means(t).values()) / len(t)
        agree = [1.0 if len({y for _, y in v}) == 1 else 0.0 for v in t.values() if len(v) > 1]
        out[arm] = {"acc": acc, "n_items": len(t), "replicates": len(reps),
                    "within_item_donor_agreement": (sum(agree) / len(agree)) if agree else None}
    pairs = {}
    names = sorted(arms)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ma, mb = item_means(outcome_table(arms, a)), item_means(outcome_table(arms, b))
            common = set(ma) & set(mb)
            pairs[f"{a} | {b}"] = sum(1 - abs(ma[k] - mb[k]) for k in common) / len(common)
    return {"arms": out, "item_concordance": pairs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    report, any_fail = {}, False
    for rd in a.run_dirs:
        R, design = load(rd)
        data = organise(R)
        C = run_checks(data, design)
        print(f"\n=== {rd}\nINTEGRITY: {len(C.failures)} failure(s)")
        for m in C.failures[:50]:
            print("  FAIL", m)
        for m in C.notes:
            print("  note", m)
        any_fail |= bool(C.failures)
        rep = {"integrity_failures": C.failures, "notes": C.notes, "settings": {}}
        for setting, arms in sorted(data.items()):
            print(f"\n--- setting: {setting}")
            for arm in sorted(arms):
                t = outcome_table(arms, arm)
                g = sum(garbage_flag(x.get("raw_answer")) for reps in [arms[arm]] for recs in reps.values()
                        for x in recs.values())
                nobs = sum(len(recs) for recs in arms[arm].values())
                f1 = item_means(outcome_table(arms, arm, "f1"))
                print(f"  {arm:28s} EM {sum(item_means(t).values())/len(t):6.1%}  F1 {sum(f1.values())/len(f1):6.1%}"
                      f"  reps {len(arms[arm])}  garbage-flagged {g}/{nobs}")
            res = []
            for name, x, y in CONTRASTS:
                if x in arms and y in arms:
                    c = contrast(arms, x, y, a.margin)
                    c["name"] = name
                    res.append(c)
                    print(f"  {name:38s} {c['diff']:+.3f}  95%CI [{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}]"
                          f"  sign-flip p={c['sign_flip_p']:.3f}  TOST(+-{a.margin}) {'yes' if c['equivalent_within_margin'] else 'no'}"
                          f"  discordant(r0) {c['per_replicate'][0]['x_only']}/{c['per_replicate'][0]['y_only']}")
            dd = did(arms, a.margin)
            if dd:
                print(f"  C7 KV-vs-text harm (DiD)              {dd['diff_in_diff']:+.3f}  95%CI "
                      f"[{dd['ci95_item_bootstrap'][0]:+.3f},{dd['ci95_item_bootstrap'][1]:+.3f}]  p={dd['sign_flip_p']:.3f}")
            rep["settings"][setting] = {"contrasts": res, "did": dd, "variance": variance_summary(arms)}
        report[rd] = rep
    out = Path(a.out) if a.out else Path(a.run_dirs[0]) / "phase1_analysis.json"
    json.dump(report, open(out, "w"), indent=2)
    print(f"\nwrote {out}")
    if any_fail:
        print("\nINTEGRITY CHECKS FAILED: results are not interpretable until fixed.")
        sys.exit(2)


if __name__ == "__main__":
    main()
