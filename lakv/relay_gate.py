"""Receiver-side relay gate (contribution C1, DELIVERABLE_1 section E).

The Finalizer can decode with the relayed cache visible ("relay stream", p_r)
or with the relayed span masked in every layer ("off stream", p_m). Masking
every layer is the exact no-relay counterfactual at the same positions
(lakv/span_mask.py), so the two streams differ ONLY in whether the relay is
read.

Two ways to use them, both here:

1. Token-level mixing (dual-stream decode, LAKVPipeline._generate_dual_stream):
       log p(y) ∝ (1 - w) log p_m(y) + w log p_r(y)
   w = 1 is ordinary relay decoding, w = 0 ignores the relay (abstain),
   w > 1 amplifies what the relay adds (relay-contrastive decoding, the
   CAD / contrastive-decoding form). For w > 1 an adaptive plausibility
   constraint (Li et al. 2023) keeps only tokens with p_r >= alpha * max p_r,
   so amplification cannot promote tokens the relay stream finds
   implausible. schedule "adacad" sets w_t = 1 + JSD_t per step (AdaCAD,
   Wang et al. 2025), i.e. contrast more where the streams disagree.

2. Item-level gate (offline, fit_gate / evaluate_policies): per item, choose
   the relay answer or the off answer from features logged during decoding.
   This is what the pre-registered kill criterion is about: the gate must
   beat the best FIXED policy (always relay / always off) by >= 3 points on
   dev, 95% CI excluding 0, on >= 2 of 3 models.

Everything here is torch/numpy only (no sklearn in the venv) and CPU-tested
in tests/test_relay_gate.py.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

STEP_FEATURES = ("jsd", "ent_relay", "ent_off", "p1_relay", "p1_off", "agree")


# ── token level ─────────────────────────────────────────────────────────────

def step_features(logits_relay: torch.Tensor, logits_off: torch.Tensor) -> Dict[str, float]:
    """Divergence/confidence features between the two next-token distributions.

    logits_*: [V] or [1, V] (raw or already-penalised logits; same treatment
    for both). JSD is in nats, bounded by ln 2.
    """
    lr = torch.log_softmax(logits_relay.float().reshape(-1), dim=-1)
    lm = torch.log_softmax(logits_off.float().reshape(-1), dim=-1)
    pr, pm = lr.exp(), lm.exp()
    mix = 0.5 * (pr + pm)
    lmix = torch.log(mix.clamp_min(1e-30))
    jsd = 0.5 * (pr * (lr - lmix)).sum() + 0.5 * (pm * (lm - lmix)).sum()
    return {
        "jsd": float(jsd.clamp_min(0.0)),
        "ent_relay": float(-(pr * lr).sum()),
        "ent_off": float(-(pm * lm).sum()),
        "p1_relay": float(pr.max()),
        "p1_off": float(pm.max()),
        "agree": float(int(pr.argmax()) == int(pm.argmax())),
    }


def adacad_weight(jsd: float) -> float:
    """AdaCAD's per-step contrast: w_t = 1 + JSD_t (JSD in nats)."""
    return 1.0 + float(jsd)


def combine_logprobs(
    logits_relay: torch.Tensor,
    logits_off: torch.Tensor,
    w: float,
    plausibility_alpha: float = 0.1,
) -> torch.Tensor:
    """(1 - w) log p_m + w log p_r, shape of the inputs.

    w == 1 returns log p_r exactly (so argmax == ordinary relay decoding);
    w == 0 returns log p_m exactly. For w > 1 tokens with
    p_r < plausibility_alpha * max p_r are set to -inf.
    """
    lr = torch.log_softmax(logits_relay.float(), dim=-1)
    if w == 1.0:
        return lr
    lm = torch.log_softmax(logits_off.float(), dim=-1)
    if w == 0.0:
        return lm
    out = (1.0 - w) * lm + w * lr
    if w > 1.0 and plausibility_alpha > 0:
        thresh = lr.max(dim=-1, keepdim=True).values + math.log(plausibility_alpha)
        out = out.masked_fill(lr < thresh, float("-inf"))
    return out


def aggregate_step_features(steps: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Item-level summary: first-step value, mean and max of every step feature.

    Empty input (the answer was EOS at step 1) gives NaNs, which the gate
    treats as missing.
    """
    out: Dict[str, float] = {"n_steps": float(len(steps))}
    for f in STEP_FEATURES:
        vals = [s[f] for s in steps]
        if vals:
            out[f"{f}_first"] = float(vals[0])
            out[f"{f}_mean"] = float(np.mean(vals))
            out[f"{f}_max"] = float(np.max(vals))
        else:
            out[f"{f}_first"] = out[f"{f}_mean"] = out[f"{f}_max"] = float("nan")
    return out


# ── item level (offline gate) ───────────────────────────────────────────────

def _standardise(X_train: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.nanmean(X_train, axis=0)
    sd = np.nanstd(X_train, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    def f(X):
        Z = (X - mu) / sd
        return np.where(np.isfinite(Z), Z, 0.0)   # missing -> training mean
    return f(X_train), f(X_test)


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, n_iter: int = 50) -> np.ndarray:
    """L2-regularised logistic regression by Newton's method. Returns [d+1]
    weights (last is the intercept, unpenalised). X must be finite."""
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1))])
    w = np.zeros(d + 1)
    R = np.eye(d + 1) * l2
    R[-1, -1] = 0.0
    for _ in range(n_iter):
        z = np.clip(Xb @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        g = Xb.T @ (p - y) + R @ w
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb + R + 1e-9 * np.eye(d + 1)
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def predict_logistic(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xb = np.hstack([X, np.ones((X.shape[0], 1))])
    return 1.0 / (1.0 + np.exp(-np.clip(Xb @ w, -30, 30)))


def _best_threshold_rule(x: np.ndarray, y_relay: np.ndarray, y_off: np.ndarray):
    """Best single-feature rule on training data: sign=+1 means 'use relay
    iff x >= t', sign=-1 means 'use relay iff x <= t'. Missing x -> relay.
    Thresholds include +-inf, so both fixed policies are candidates.
    Returns (accuracy, sign, t); ties keep the first (always-relay-like) rule."""
    best = (-1.0, 1, float("-inf"))
    finite = np.isfinite(x)
    cand = np.unique(x[finite]) if finite.any() else np.array([], float)
    thresholds = np.concatenate([[-np.inf], cand, [np.inf]])
    for sign in (1, -1):
        for t in thresholds:
            use = _apply_threshold(x, sign, float(t))
            acc = float(np.mean(np.where(use, y_relay, y_off)))
            if acc > best[0] + 1e-12:
                best = (acc, sign, float(t))
    return best


def _apply_threshold(x: np.ndarray, sign: int, t: float) -> np.ndarray:
    finite = np.isfinite(x)
    return np.where(finite, (x >= t) if sign == 1 else (x <= t), True)


def cv_folds(n: int, n_folds: int, seed: int) -> List[np.ndarray]:
    perm = np.random.default_rng(seed).permutation(n)
    return [perm[i::n_folds] for i in range(n_folds)]


def evaluate_policies(
    X: np.ndarray,
    feature_names: Sequence[str],
    y_relay: np.ndarray,
    y_off: np.ndarray,
    n_folds: int = 5,
    seed: int = 0,
    l2: float = 1.0,
    n_boot: int = 10000,
) -> Dict[str, object]:
    """Cross-validated item-level gate vs fixed policies.

    y_relay / y_off: per-item correctness (0/1) of the relay answer and the
    off answer. Gate decisions on each held-out fold come from a model fit on
    the other folds only. The fixed baseline is the better of always-relay /
    always-off chosen on the FULL data (hindsight; favours the baseline, so
    the comparison is conservative for the gate).

    Returns accuracies, the per-item paired difference gate - best_fixed with
    a bootstrap 95% CI, the oracle upper bound, and which single feature the
    threshold rule picked per fold.
    """
    X = np.asarray(X, float)
    y_relay = np.asarray(y_relay, float)
    y_off = np.asarray(y_off, float)
    n = len(y_relay)
    if X.shape[0] != n or len(y_off) != n:
        raise ValueError("X, y_relay, y_off must have the same number of items")

    acc_relay, acc_off = y_relay.mean(), y_off.mean()
    best_fixed_name = "always_relay" if acc_relay >= acc_off else "always_off"
    best_fixed = y_relay if acc_relay >= acc_off else y_off
    oracle = np.maximum(y_relay, y_off)

    use_logit = np.ones(n, bool)
    use_thresh = np.ones(n, bool)
    picked: List[str] = []
    for test in cv_folds(n, n_folds, seed):
        train = np.setdiff1d(np.arange(n), test)
        Xtr, Xte = _standardise(X[train], X[test])
        # Target: does relay do better than off on this item? Items where both
        # agree carry no signal for the choice; weight them out by fitting on
        # discordant items only (fall back to "relay" if none).
        disc = y_relay[train] != y_off[train]
        if disc.sum() >= 4 and len(np.unique(y_relay[train][disc])) == 2:
            w = fit_logistic(Xtr[disc], y_relay[train][disc], l2=l2)
            use_logit[test] = predict_logistic(w, Xte) >= 0.5
        else:
            use_logit[test] = acc_relay >= acc_off
        best = (-1.0, 0, 1, float("inf"))
        for j in range(X.shape[1]):
            acc, sign, t = _best_threshold_rule(X[train, j], y_relay[train], y_off[train])
            if acc > best[0]:
                best = (acc, j, sign, t)
        _, j, sign, t = best
        picked.append(feature_names[j])
        use_thresh[test] = _apply_threshold(X[test, j], sign, t)

    out: Dict[str, object] = {
        "n": n, "acc_always_relay": float(acc_relay), "acc_always_off": float(acc_off),
        "best_fixed": best_fixed_name, "acc_oracle": float(oracle.mean()),
        "threshold_features_picked": picked,
    }
    rng = np.random.default_rng(seed)
    B = rng.integers(0, n, (n_boot, n))
    for name, use in (("logistic", use_logit), ("threshold", use_thresh)):
        y_gate = np.where(use, y_relay, y_off)
        diff = y_gate - best_fixed
        bs = diff[B].mean(axis=1)
        out[f"acc_gate_{name}"] = float(y_gate.mean())
        out[f"frac_relay_{name}"] = float(use.mean())
        out[f"delta_{name}_vs_best_fixed"] = float(diff.mean())
        out[f"delta_{name}_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out[f"discordant_{name}"] = [int(((y_gate == 1) & (best_fixed == 0)).sum()),
                                     int(((y_gate == 0) & (best_fixed == 1)).sum())]
    return out


def passes_kill_criterion(result: Dict[str, object], gate: str = "logistic",
                          min_gain: float = 0.03) -> bool:
    """Pre-registered per-model criterion: gain >= min_gain AND CI lower > 0."""
    d = result[f"delta_{gate}_vs_best_fixed"]
    lo = result[f"delta_{gate}_ci95"][0]
    return bool(d >= min_gain and lo > 0)
