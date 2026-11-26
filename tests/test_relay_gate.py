"""Relay gate (lakv/relay_gate.py) and the dual-stream final-hop decode.

CPU only. Pure-function tests need nothing; the end-to-end tests reuse
tests/test_phase1_audit_modes.py's tiny random Qwen2 pipeline (skipped if the
Qwen tokenizer is not cached).
"""

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lakv.relay_gate import (
    aggregate_step_features, combine_logprobs, evaluate_policies, fit_logistic,
    passes_kill_criterion, predict_logistic, step_features, adacad_weight,
)


# ─── token level ────────────────────────────────────────────────────────────

def test_step_features_identical_and_different():
    torch.manual_seed(0)
    a = torch.randn(50)
    f = step_features(a, a)
    assert f["jsd"] == pytest.approx(0.0, abs=1e-6)
    assert f["agree"] == 1.0
    assert f["ent_relay"] == pytest.approx(f["ent_off"])
    b = torch.full((50,), -10.0); b[3] = 10.0
    c = torch.full((50,), -10.0); c[7] = 10.0
    g = step_features(b, c)
    assert g["agree"] == 0.0
    assert 0.6 < g["jsd"] <= math.log(2) + 1e-6   # near-disjoint -> close to ln 2


def test_combine_logprobs_endpoints_and_plausibility():
    torch.manual_seed(1)
    lr, lm = torch.randn(1, 30), torch.randn(1, 30)
    assert torch.allclose(combine_logprobs(lr, lm, 1.0), torch.log_softmax(lr, -1))
    assert torch.allclose(combine_logprobs(lr, lm, 0.0), torch.log_softmax(lm, -1))
    mid = combine_logprobs(lr, lm, 0.5)
    assert torch.allclose(mid, 0.5 * torch.log_softmax(lr, -1) + 0.5 * torch.log_softmax(lm, -1))
    # w > 1: tokens implausible under the relay stream are excluded.
    pr = torch.softmax(lr, -1)
    out = combine_logprobs(lr, lm, 2.0, plausibility_alpha=0.5)
    implausible = pr < 0.5 * pr.max()
    assert torch.isinf(out[implausible]).all()
    assert torch.isfinite(out[~implausible]).all()
    assert adacad_weight(0.3) == pytest.approx(1.3)


def test_aggregate_features_empty_and_values():
    e = aggregate_step_features([])
    assert e["n_steps"] == 0 and math.isnan(e["jsd_mean"])
    steps = [{"jsd": 0.1, "ent_relay": 1, "ent_off": 2, "p1_relay": .9, "p1_off": .5, "agree": 1},
             {"jsd": 0.3, "ent_relay": 3, "ent_off": 2, "p1_relay": .7, "p1_off": .5, "agree": 0}]
    a = aggregate_step_features(steps)
    assert a["jsd_first"] == 0.1 and a["jsd_max"] == 0.3
    assert a["jsd_mean"] == pytest.approx(0.2) and a["agree_mean"] == 0.5


# ─── item level ─────────────────────────────────────────────────────────────

def test_fit_logistic_recovers_direction():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2))
    y = (X[:, 0] + 0.1 * rng.normal(size=400) > 0).astype(float)
    w = fit_logistic(X, y, l2=0.1)
    assert w[0] > 1.0 and abs(w[1]) < 0.5 * w[0]
    assert ((predict_logistic(w, X) >= 0.5) == (y == 1)).mean() > 0.9


def _synthetic(n, informative, seed=0):
    rng = np.random.default_rng(seed)
    y_relay = rng.integers(0, 2, n).astype(float)
    y_off = rng.integers(0, 2, n).astype(float)
    signal = (y_relay - y_off) + (0.2 * rng.normal(size=n) if informative else 0)
    x = signal if informative else rng.normal(size=n)
    noise = rng.normal(size=n)
    return np.stack([x, noise], 1), y_relay, y_off


def test_gate_finds_informative_feature_and_passes_criterion():
    X, yr, yo = _synthetic(300, informative=True)
    res = evaluate_policies(X, ["sig", "noise"], yr, yo, n_boot=2000)
    assert res["acc_gate_logistic"] > max(res["acc_always_relay"], res["acc_always_off"]) + 0.1
    assert res["acc_gate_logistic"] <= res["acc_oracle"] + 1e-12
    assert set(res["threshold_features_picked"]) == {"sig"}
    assert passes_kill_criterion(res, "logistic") and passes_kill_criterion(res, "threshold")


def test_gate_with_uninformative_features_does_not_pass():
    X, yr, yo = _synthetic(300, informative=False, seed=3)
    res = evaluate_policies(X, ["a", "b"], yr, yo, n_boot=2000)
    assert not passes_kill_criterion(res, "logistic")
    lo, hi = res["delta_logistic_ci95"]
    assert lo < 0.0 + 1e-12   # no reliable gain from noise


def test_gate_handles_missing_features():
    X, yr, yo = _synthetic(120, informative=True, seed=5)
    X[::7, 0] = np.nan
    res = evaluate_policies(X, ["sig", "noise"], yr, yo, n_boot=500)
    assert np.isfinite(res["acc_gate_logistic"])


def test_decode_suffix_parsing():
    from lakv.evaluator import parse_config_variants, parse_audit_config_name
    p = parse_config_variants("C_mask__rw1.5")
    assert (p["base"], p["final_decode"], p["relay_weight"], p["relay_weight_schedule"]) == \
        ("C_mask", "dual", 1.5, "fixed")
    p = parse_config_variants("A__adacad")
    assert (p["base"], p["final_decode"], p["relay_weight_schedule"]) == ("A", "dual", "adacad")
    p = parse_config_variants("A__rw0")
    assert p["relay_weight"] == 0.0 and p["final_decode"] == "dual"
    p = parse_config_variants("D_mask")
    assert p["final_decode"] == "standard"
    assert parse_audit_config_name("A_audit_masked__rw1")[:3] == ("A", "A", "masked")


# ─── end to end on a tiny random model ──────────────────────────────────────

def _factory():
    from tests.test_phase1_audit_modes import _tiny_pipeline_factory
    return _tiny_pipeline_factory()


Q = "Context:\n[A] Alpha was written by Bob.\n\nQuestion: Who wrote Alpha?"


def _run(make, mode="none", **cfg):
    pipe = make(mode)
    for k, v in cfg.items():
        setattr(pipe.config, k, v)
    return pipe.run(Q)


def test_dual_stream_w1_reproduces_relay_decode():
    make, _ = _factory()
    std = _run(make)
    dual = _run(make, final_decode="dual", relay_weight=1.0)
    assert dual.answer == std.answer
    assert dual.dual_stream is not None and dual.dual_stream["relay_weight"] == 1.0
    assert dual.dual_stream["n_tokens"] >= 1
    assert std.dual_stream is None


def test_dual_stream_w0_reproduces_all_layers_masked_decode():
    make, _ = _factory()
    masked = _run(make, mode="masked")
    dual0 = _run(make, final_decode="dual", relay_weight=0.0)
    assert dual0.answer == masked.answer


def test_dual_stream_adacad_runs_and_logs_weights():
    make, _ = _factory()
    r = _run(make, final_decode="dual", relay_weight_schedule="adacad")
    ds = r.dual_stream
    assert ds["schedule"] == "adacad" and ds["relay_weight"] is None
    if ds["n_tokens"]:
        assert 1.0 <= ds["mean_weight"] <= 1.0 + math.log(2) + 1e-6
        assert 0.0 <= ds["features"]["jsd_mean"] <= math.log(2) + 1e-6


def test_reliance_counterfactual_ignores_span_mask():
    """Regression (2026-11-26): the no-cache counterfactual used to run inside
    the span-mask context, so under a span mask the receiver's OWN prompt was
    masked. It must now be identical with and without the span mask."""
    make, _ = _factory()
    plain = _run(make, measure_cache_reliance=True, reliance_attention=False)
    masked = _run(make, mode="masked", measure_cache_reliance=True, reliance_attention=False)
    assert plain.cache_reliance is not None and masked.cache_reliance is not None
    assert masked.cache_reliance.answer_no_cache == plain.cache_reliance.answer_no_cache
    assert masked.cache_reliance.logprob_without_cache == pytest.approx(
        plain.cache_reliance.logprob_without_cache, abs=1e-5)


def test_masked_counterfactual_equals_masked_decode():
    """reliance_counterfactual='masked' is the same-position no-relay decode:
    under the all-layers-masked audit mode, real == counterfactual."""
    make, _ = _factory()
    r = _run(make, mode="masked", measure_cache_reliance=True, reliance_attention=False,
             reliance_counterfactual="masked")
    rel = r.cache_reliance
    assert rel.answer_no_cache == r.answer
    if rel.n_answer_tokens:
        assert rel.logprob_gain == pytest.approx(0.0, abs=1e-5)
