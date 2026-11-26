"""Power / sample-size simulation for the Phase 1 confirmatory design.

Generative model (crossed random effects, logistic):
    logit P(y_{i,a,r} = 1) = beta_a + u_i + w_{i,a} + v_{d(i,r)} * [a is a donor arm]
    u_i ~ N(0, s_u^2)      item difficulty shared by all arms
    w_{i,a} ~ N(0, s_w^2)  item-by-arm deviation (drives discordance between arms)
    v_d ~ N(0, s_v^2)      donor effect (drives disagreement across an item's donors)
Each item gets K donors (distinct) from a pool of P, assigned as in
lakv.causal_audit.build_donor_schedule (balanced).

Fitting: (s_u, s_w, s_v) by grid search so simulated moments match the
pilot's (accuracies, item-level concordance between the two arms, and
within-item agreement across donors). With n=20 these estimates are noisy;
the script therefore also prints a sensitivity grid over the nuisance
parameters instead of a single "required n".

Tests evaluated per simulated dataset (mirroring analyze_phase1.py):
  * superiority: item-level paired t-test on per-item differences (fast
    stand-in for the sign-flip test; same estimand), alpha = 0.05 two-sided;
  * equivalence (TOST): 90% CI of the mean difference within +-margin.
Note: the t-based CI ignores donor-level clustering; the analysis uses the
two-way bootstrap, which is wider when s_v is large. --donor_inflation applies
a conservative variance inflation (default 1.0 = none).

Usage:
    python docs/reassessment/phase1/power_sim.py --acc_y 0.48 --acc_x 0.42 --concordance 0.7 \
        --donor_agreement 0.8 --n_grid 100 150 200 300 --pool 60 --donors_per_item 3
    python docs/reassessment/phase1/power_sim.py --from_analysis results/.../phase1_analysis.json \
        --setting nopass --x kv:mismatched_natural --y kv:dropped
"""
import argparse
import json
import math

import numpy as np


def logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def simulate(rng, n, P, K, beta_x, beta_y, s_u, s_w, s_v):
    u = rng.normal(0, s_u, n)
    v = rng.normal(0, s_v, P)
    perm = rng.permutation(P)
    step = max(P // K, 1)
    yy = (rng.random(n) < 1 / (1 + np.exp(-(beta_y + u + rng.normal(0, s_w, n))))).astype(float)
    wx = rng.normal(0, s_w, n)
    xs = np.empty((n, K))
    for r in range(K):
        d = perm[(np.arange(n) + r * step) % P]
        xs[:, r] = rng.random(n) < 1 / (1 + np.exp(-(beta_x + u + wx + v[d])))
    return xs, yy


def moments(xs, yy):
    mx = xs.mean(1)
    conc = 1 - np.abs(mx - yy).mean()
    agree = (xs.min(1) == xs.max(1)).mean() if xs.shape[1] > 1 else np.nan
    return xs.mean(), yy.mean(), conc, agree


def calibrate_betas(rng, acc_x, acc_y, s_u, s_w, s_v, n=20000):
    """Find beta so the MARGINAL accuracy matches (random effects shrink it)."""
    def solve(target, sd):
        z = rng.normal(0, sd, n)
        lo, hi = -10.0, 10.0
        for _ in range(50):
            mid = (lo + hi) / 2
            if (1 / (1 + np.exp(-(mid + z)))).mean() < target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    return solve(acc_x, math.sqrt(s_u**2 + s_w**2 + s_v**2)), solve(acc_y, math.sqrt(s_u**2 + s_w**2))


def fit(rng, acc_x, acc_y, conc, agree, P, K):
    best = None
    for s_u in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0):
        for s_w in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
            for s_v in (0.0, 0.25, 0.5, 1.0, 1.5):
                bx, by = calibrate_betas(rng, acc_x, acc_y, s_u, s_w, s_v)
                xs, yy = simulate(rng, 4000, P, K, bx, by, s_u, s_w, s_v)
                _, _, c, a = moments(xs, yy)
                err = (c - conc) ** 2 + (0 if agree is None or np.isnan(a) else (a - agree) ** 2)
                if best is None or err < best[0]:
                    best = (err, s_u, s_w, s_v)
    return best[1:]


def power(rng, n, P, K, acc_x, acc_y, s_u, s_w, s_v, margin, reps, inflation):
    bx, by = calibrate_betas(rng, acc_x, acc_y, s_u, s_w, s_v)
    sup = eq = 0
    for _ in range(reps):
        xs, yy = simulate(rng, n, P, K, bx, by, s_u, s_w, s_v)
        d = xs.mean(1) - yy
        m, se = d.mean(), d.std(ddof=1) / math.sqrt(n) * math.sqrt(inflation)
        if se == 0:
            continue
        t = m / se
        sup += abs(t) > 1.97
        eq += (m - 1.65 * se > -margin) and (m + 1.65 * se < margin)
    return sup / reps, eq / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc_x", type=float)
    ap.add_argument("--acc_y", type=float)
    ap.add_argument("--concordance", type=float, default=0.7)
    ap.add_argument("--donor_agreement", type=float, default=0.8)
    ap.add_argument("--from_analysis")
    ap.add_argument("--setting")
    ap.add_argument("--x")
    ap.add_argument("--y")
    ap.add_argument("--n_grid", type=int, nargs="+", default=[100, 150, 200, 300, 400])
    ap.add_argument("--pool", type=int, default=60)
    ap.add_argument("--donors_per_item", type=int, default=3)
    ap.add_argument("--effects", type=float, nargs="+", default=[0.0, -0.05, -0.10, -0.15, -0.20],
                    help="true acc_x - acc_y values to evaluate (acc_y held at its estimate)")
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--donor_inflation", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    if a.from_analysis:
        rep = json.load(open(a.from_analysis))
        found = [r["settings"][a.setting]["variance"] for r in rep.values() if a.setting in r["settings"]]
        if not found:
            raise SystemExit(f"setting {a.setting!r} not in {a.from_analysis}")
        st = found[0]
        a.acc_x, a.acc_y = st["arms"][a.x]["acc"], st["arms"][a.y]["acc"]
        key = f"{a.x} | {a.y}" if f"{a.x} | {a.y}" in st["item_concordance"] else f"{a.y} | {a.x}"
        a.concordance = st["item_concordance"][key]
        a.donor_agreement = st["arms"][a.x]["within_item_donor_agreement"]
    s_u, s_w, s_v = fit(rng, a.acc_x, a.acc_y, a.concordance, a.donor_agreement, a.pool, a.donors_per_item)
    print(f"inputs: acc_x={a.acc_x:.3f} acc_y={a.acc_y:.3f} concordance={a.concordance:.3f} "
          f"donor_agreement={a.donor_agreement}  -> fitted s_u={s_u} s_w={s_w} s_v={s_v}")
    print(f"pool={a.pool} donors/item={a.donors_per_item} margin=+-{a.margin} reps={a.reps}")
    print(f"{'n':>5s} " + " ".join(f"{'d=%+.2f' % e:>16s}" for e in a.effects))
    for n in a.n_grid:
        row = []
        for e in a.effects:
            sup, eq = power(rng, n, a.pool, a.donors_per_item, a.acc_y + e, a.acc_y, s_u, s_w, s_v,
                            a.margin, a.reps, a.donor_inflation)
            row.append(f"sup {sup:.2f}/eq {eq:.2f}")
        print(f"{n:5d} " + " ".join(f"{c:>16s}" for c in row))
    print("\nsup = P(reject no-difference, alpha .05); eq = P(TOST establishes |diff| < margin).")
    print("Read 'eq' in the d=+0.00 column for 'no clean harm' claims; 'sup' in the other columns for harm.")


if __name__ == "__main__":
    main()
