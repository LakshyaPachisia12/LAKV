"""CPU tests for harness/a1_checks.py (gate A1 helpers)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.a1_checks import (  # noqa: E402
    cache_token_stream,
    check_forward_call,
    first_divergence,
    gate_verdict,
    generated_tokens_in_cache,
    kv_difference,
    logit_agreement,
)


def _hops():
    return [
        {"prompt_ids": [1, 2, 3], "gen_ids": [10, 11, 12], "n_gen_in_cache": 2},
        {"prompt_ids": [4, 5], "gen_ids": [20, 21], "n_gen_in_cache": 1},
        {"prompt_ids": [6], "gen_ids": [30], "n_gen_in_cache": 0},
    ]


def test_stream_for_first_hop_is_empty():
    assert cache_token_stream(_hops(), 0) == []


def test_stream_drops_tokens_not_in_cache():
    assert cache_token_stream(_hops(), 1) == [1, 2, 3, 10, 11]
    assert cache_token_stream(_hops(), 2) == [1, 2, 3, 10, 11, 4, 5, 20]


def test_generated_tokens_in_cache():
    assert generated_tokens_in_cache([]) == 0
    assert generated_tokens_in_cache([7]) == 0
    assert generated_tokens_in_cache([7, 8, 9]) == 2


def _call(**overrides):
    call = {"past_len": 5, "input_len": 3, "pos_start": 5, "pos_end": 7,
            "mask_len": 8, "mask_zeros": 0}
    call.update(overrides)
    return call


def test_continuous_call_has_no_problems():
    assert check_forward_call(_call()) == []


def test_derived_positions_and_no_mask_are_accepted():
    assert check_forward_call(_call(pos_start=None, pos_end=None, mask_len=None, mask_zeros=None)) == []


def test_position_gap_is_caught():
    problems = check_forward_call(_call(pos_start=6, pos_end=8))
    assert len(problems) == 2


def test_position_overlap_is_caught():
    assert check_forward_call(_call(pos_start=0, pos_end=2))


def test_short_mask_is_caught():
    assert check_forward_call(_call(mask_len=3))


def test_hidden_positions_are_caught():
    assert check_forward_call(_call(mask_zeros=2))


def test_identical_logits_agree_fully():
    logits = torch.randn(4, 10)
    result = logit_agreement(logits, logits.clone())
    assert result["n_positions"] == 4
    assert result["top1_agree"] == 1.0
    assert result["max_abs_diff"] == 0.0
    assert abs(result["mean_kl"]) < 1e-6


def test_flipped_argmax_is_counted():
    a = torch.zeros(2, 3)
    a[0, 0] = 5.0
    a[1, 1] = 5.0
    b = a.clone()
    b[1] = torch.tensor([0.0, 0.0, 5.0])
    result = logit_agreement(a, b)
    assert result["top1_agree"] == 0.5
    assert result["max_abs_diff"] == 5.0
    assert result["max_kl"] > 1.0


def test_near_tie_flip_is_not_decisive():
    a = torch.zeros(2, 3)
    a[0] = torch.tensor([5.0, 0.0, 0.0])       # decisive, same in both
    a[1] = torch.tensor([1.0, 1.1, 0.0])       # near tie, argmax 1
    b = a.clone()
    b[1] = torch.tensor([1.1, 1.0, 0.0])       # near tie, argmax 0 (flipped)
    result = logit_agreement(a, b, decisive_margin=1.0)
    assert result["top1_agree"] == 0.5
    assert result["n_decisive"] == 1
    assert result["top1_agree_decisive"] == 1.0


def test_decisive_flip_is_counted():
    a = torch.tensor([[0.0, 5.0, 0.0]])
    b = torch.tensor([[5.0, 0.0, 0.0]])
    result = logit_agreement(a, b, decisive_margin=1.0)
    assert result["n_decisive"] == 1
    assert result["top1_agree_decisive"] == 0.0


def test_logit_shape_mismatch_raises():
    with pytest.raises(ValueError):
        logit_agreement(torch.zeros(2, 3), torch.zeros(3, 3))


def _kv(seed, layers=2):
    gen = torch.Generator().manual_seed(seed)
    return [(torch.randn(1, 2, 4, 8, generator=gen), torch.randn(1, 2, 4, 8, generator=gen))
            for _ in range(layers)]


def test_kv_difference_zero_for_same_cache():
    kv = _kv(0)
    result = kv_difference(kv, [(k.clone(), v.clone()) for k, v in kv])
    assert result["max_abs_diff"] == 0.0
    assert result["relative_error"] == 0.0


def test_kv_difference_detects_change():
    kv_a = _kv(0)
    kv_b = [(k.clone(), v.clone()) for k, v in kv_a]
    kv_b[1][1][0, 0, 0, 0] += 3.0
    result = kv_difference(kv_a, kv_b)
    assert result["max_abs_diff"] == pytest.approx(3.0, abs=1e-5)
    assert result["relative_error"] > 0


def test_kv_difference_layer_mismatch_raises():
    with pytest.raises(ValueError):
        kv_difference(_kv(0, layers=2), _kv(0, layers=3))


def _row(same=True, top1=1.0, cont=0, length=0):
    return {"same_parsed_answer": same, "top1_agree_min": top1,
            "n_continuity_problems": cont, "n_length_problems": length}


def test_verdict_passes_clean_run():
    rows = [_row() for _ in range(50)]
    rows[0] = _row(same=False)
    rows[1] = _row(same=False)
    verdict = gate_verdict(rows)
    assert verdict["passed"]
    assert verdict["n_same_parsed_answer"] == 48


def test_verdict_fails_on_answer_disagreement():
    rows = [_row() for _ in range(50)]
    for i in range(3):
        rows[i] = _row(same=False)
    assert not gate_verdict(rows)["passed"]


def test_verdict_fails_on_continuity_problem():
    rows = [_row() for _ in range(50)]
    rows[5] = _row(cont=1)
    assert not gate_verdict(rows)["passed"]


def test_verdict_fails_on_low_top1():
    rows = [_row() for _ in range(50)]
    rows[5] = _row(top1=0.9)
    assert not gate_verdict(rows)["passed"]


def test_verdict_empty_fails():
    assert not gate_verdict([])["passed"]


def test_first_divergence():
    assert first_divergence([1, 2, 3], [1, 2, 3]) is None
    assert first_divergence([1, 2, 3], [1, 9, 3]) == 1
    assert first_divergence([1, 2], [1, 2, 3]) == 2


# ── frozen-rule helpers (row_mean_kl_max, pooled_top1, KL limit) ────────────

from harness.a1_checks import pooled_top1, row_mean_kl_max  # noqa: E402


def _comp(n, top1, n_dec, top1_dec, kl):
    return {"logits": {"n_positions": n, "top1_agree": top1, "n_decisive": n_dec,
                       "top1_agree_decisive": top1_dec, "mean_kl": kl}}


def test_row_mean_kl_max_takes_largest_hop():
    row = {"hop_comparisons": [_comp(10, 1.0, 5, 1.0, 0.01), _comp(10, 1.0, 5, 1.0, 0.03),
                               {"hop": 3, "length_ok": False}]}
    assert row_mean_kl_max(row) == 0.03


def test_row_mean_kl_max_without_logits_is_zero():
    assert row_mean_kl_max({"hop_comparisons": [{"length_ok": False}]}) == 0.0


def test_pooled_top1_weights_by_positions():
    rows = [{"hop_comparisons": [_comp(100, 0.9, 50, 1.0, 0.0)]},
            {"hop_comparisons": [_comp(300, 1.0, 150, 0.98, 0.0)]}]
    pooled = pooled_top1(rows)
    assert pooled["n_positions_all"] == 400
    assert pooled["n_positions_decisive"] == 200
    assert pooled["top1_agree_all_positions"] == pytest.approx((90 + 300) / 400)
    assert pooled["top1_agree_decisive_positions"] == pytest.approx((50 + 147) / 200)


def test_pooled_top1_empty_gives_none():
    pooled = pooled_top1([])
    assert pooled["top1_agree_all_positions"] is None
    assert pooled["top1_agree_decisive_positions"] is None


def _kl_row(kl):
    row = _row()
    row["hop_comparisons"] = [_comp(10, 1.0, 5, 1.0, kl)]
    return row


def test_verdict_kl_limit():
    rows = [_kl_row(0.001) for _ in range(20)]
    assert gate_verdict(rows, max_mean_kl=0.05)["passed"]
    rows[3] = _kl_row(0.2)
    verdict = gate_verdict(rows, max_mean_kl=0.05)
    assert not verdict["passed"]
    assert verdict["n_questions_high_kl"] == 1


def test_verdict_without_kl_limit_ignores_kl():
    rows = [_kl_row(0.9) for _ in range(20)]
    assert gate_verdict(rows)["passed"]
