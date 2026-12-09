"""ACL experiment C (lakv/context_ablation.py): real_sinks_only and real_top10_ctx. CPU only, tiny random model."""
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from harness.condition_plan import make_plan  # noqa: E402
from harness.delegation_arms import DelegationArm, delegation_arm  # noqa: E402
from harness.arm_parity import make_tiny_model  # noqa: E402
from lakv.anchor_table import AnchorTable  # noqa: E402
from lakv.context_ablation import (SINK_TOKENS, answer_to_context_scores, eager_attention,  # noqa: E402
                                   rope_shift_k_per_token, select_positions, splice_counts,
                                   splice_selected_child_kv)
from lakv.rlm_repl_kv import RLMKVSession  # noqa: E402
from test_delegation_v2 import PASSAGES, make_session, script_root  # noqa: E402

THETA = 1e6


def random_kv(n, n_layers=2, heads=2, dim=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple((torch.randn(1, heads, n, dim, generator=g), torch.randn(1, heads, n, dim, generator=g))
                 for _ in range(n_layers))


# ── which positions are kept ────────────────────────────────────────────────

def test_sinks_mode_keeps_the_first_eight_and_the_whole_answer():
    keep = select_positions(prompt_len=30, total_len=40, mode="sinks")
    assert keep == list(range(8)) + list(range(30, 40))


def test_top10_keeps_sinks_the_top_scored_context_and_the_answer_in_order():
    scores = [0.0] * 50
    for j, v in {12: 0.9, 20: 0.8, 33: 0.7, 41: 0.6, 45: 0.5, 3: 5.0}.items():   # 3 is a sink: never chosen as context
        scores[j] = v
    keep = select_positions(prompt_len=50, total_len=60, mode="top10", scores=scores)
    n_top = math.ceil(0.10 * 50)
    assert n_top == 5
    assert keep == list(range(8)) + [12, 20, 33, 41, 45] + list(range(50, 60))
    assert keep == sorted(keep)


def test_top10_count_rounds_up_and_ties_go_to_the_earlier_position():
    keep = select_positions(prompt_len=31, total_len=31 + 2, mode="top10", scores=[1.0] * 31)
    assert math.ceil(0.10 * 31) == 4
    assert keep[8:12] == [8, 9, 10, 11] and keep[12:] == [31, 32]


def test_a_short_prompt_has_fewer_sinks_and_no_room_for_context():
    assert select_positions(5, 9, "sinks") == [0, 1, 2, 3, 4, 5, 6, 7, 8]       # all 5 prompt tokens + 4 answer tokens
    assert select_positions(5, 9, "top10", scores=[1.0] * 5) == list(range(9))


def test_select_positions_refuses_bad_input():
    with pytest.raises(ValueError):
        select_positions(10, 12, "bogus")
    with pytest.raises(ValueError):
        select_positions(10, 12, "top10")                       # no scores
    with pytest.raises(ValueError):
        select_positions(10, 12, "top10", scores=[0.0] * 3)
    with pytest.raises(ValueError):
        select_positions(0, 12, "sinks")
    with pytest.raises(ValueError):
        select_positions(13, 12, "sinks")


# ── RoPE re-basing ──────────────────────────────────────────────────────────

def test_per_token_shift_equals_the_scalar_shift_when_every_shift_is_the_same():
    k = torch.randn(1, 2, 6, 8, generator=torch.Generator().manual_seed(1))
    got = rope_shift_k_per_token(k, torch.full((6,), 17), THETA)
    assert torch.allclose(got, AnchorTable._rope_shift_k(k, shift=17, theta=THETA), atol=1e-5)
    assert rope_shift_k_per_token(k, torch.zeros(6, dtype=torch.long), THETA) is k


def test_per_token_shift_moves_each_key_from_its_old_position_to_its_new_one():
    """rotate(raw, old) then shift by (new - old) must equal rotate(raw, new), position by position."""
    raw = torch.randn(1, 2, 5, 8, generator=torch.Generator().manual_seed(2))
    old = torch.tensor([0, 1, 7, 20, 21])
    new = torch.tensor([100, 101, 102, 103, 104])
    at_old = rope_shift_k_per_token(raw, old, THETA)
    moved = rope_shift_k_per_token(at_old, new - old, THETA)
    assert torch.allclose(moved, rope_shift_k_per_token(raw, new, THETA), atol=1e-4)


def test_splicing_only_the_answer_equals_the_existing_answer_only_splice():
    root, child, plen = random_kv(11, seed=3), random_kv(30, seed=4), 21
    ours = splice_selected_child_kv(root, child, list(range(plen, 30)), THETA)
    ref = RLMKVSession.splice_child_kv(root, child, THETA, answer_only_from=plen)
    for (k1, v1), (k2, v2) in zip(ours, ref):
        assert torch.allclose(k1, k2, atol=1e-5) and torch.equal(v1, v2)


def test_splicing_every_position_equals_the_whole_cache_splice():
    root, child = random_kv(11, seed=3), random_kv(30, seed=4)
    ours = splice_selected_child_kv(root, child, list(range(30)), THETA)
    ref = RLMKVSession.splice_child_kv(root, child, THETA, answer_only_from=0)
    for (k1, v1), (k2, v2) in zip(ours, ref):
        assert torch.allclose(k1, k2, atol=1e-5) and torch.equal(v1, v2)


def test_a_subset_splice_has_contiguous_positions_and_keeps_the_values_untouched():
    root, child = random_kv(11, seed=3), random_kv(30, seed=4)
    keep = [0, 1, 2, 3, 4, 5, 6, 7, 14, 22, 23, 24, 25, 26, 27, 28, 29]
    out = splice_selected_child_kv(root, child, keep, THETA)
    assert int(out[0][0].shape[2]) == 11 + len(keep)
    for (rk, rv), (ck, cv), (ok, ov) in zip(root, child, out):
        assert torch.equal(ok[:, :, :11], rk) and torch.equal(ov[:, :, :11], rv)
        assert torch.equal(ov[:, :, 11:], cv[:, :, keep])
        # each kept key sits at root_len + its rank; its original position was keep[rank]
        for rank in (0, 8, 9, 16):
            raw = AnchorTable._rope_shift_k(ck[:, :, keep[rank]:keep[rank] + 1], shift=-keep[rank], theta=THETA)
            want = AnchorTable._rope_shift_k(raw, shift=11 + rank, theta=THETA)
            assert torch.allclose(ok[:, :, 11 + rank:12 + rank], want, atol=1e-4)


def test_splice_selected_refuses_unsorted_or_duplicate_positions():
    with pytest.raises(ValueError):
        splice_selected_child_kv(random_kv(3), random_kv(10), [4, 2], THETA)
    with pytest.raises(ValueError):
        splice_selected_child_kv(random_kv(3), random_kv(10), [2, 2], THETA)


def test_splice_counts():
    assert splice_counts(30, 40, list(range(8)) + list(range(30, 40))) == {
        "prompt_len": 30, "child_cache_len": 40, "context_kept": 8, "answer_kept": 10, "relayed_tokens": 18}


# ── answer -> context attention ─────────────────────────────────────────────

def tiny():
    return make_tiny_model(50, [1])


def test_eager_attention_switches_and_restores_even_on_error():
    model = tiny()
    before = model.config._attn_implementation
    with eager_attention(model):
        assert model.config._attn_implementation == "eager"
    assert model.config._attn_implementation == before
    with pytest.raises(RuntimeError, match="boom"):
        with eager_attention(model):
            raise RuntimeError("boom")
    assert model.config._attn_implementation == before


def test_answer_to_context_scores_match_a_direct_attention_read():
    model = tiny()
    ids = torch.randint(2, 50, (24,), generator=torch.Generator().manual_seed(9)).tolist()
    plen = 16
    scores = answer_to_context_scores(model, ids, plen, "cpu")
    assert scores.shape == (plen,) and bool((scores >= 0).all())
    model.set_attn_implementation("eager")
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]), output_attentions=True, use_cache=False)
    want = torch.stack([a[0, :, plen:, :plen].float().mean(dim=(0, 1)) for a in out.attentions]).mean(dim=0)
    assert torch.allclose(scores, want, atol=1e-6)
    assert float(scores.sum()) <= 1.0 + 1e-5          # the answer tokens also attend to each other, so less than all


def test_scoring_needs_an_answer_region():
    with pytest.raises(ValueError):
        answer_to_context_scores(tiny(), [2, 3, 4, 5], 4, "cpu")


# ── arms and plan ───────────────────────────────────────────────────────────

def test_the_new_arms_exist_in_v2_only_and_need_no_donor_pool():
    assert delegation_arm("real_sinks_only", "cache", "delegation_v2") == DelegationArm("kv", "none", splice_sinks_only=True)
    assert delegation_arm("real_top10_ctx", "cache", "delegation_v2") == DelegationArm("kv", "none", splice_top_ctx=True)
    for arm in ("real_sinks_only", "real_top10_ctx"):
        with pytest.raises(NotImplementedError):
            delegation_arm(arm, "cache", "delegation")
        assert not delegation_arm(arm, "cache", "delegation_v2").needs_donor_pool


def test_make_plan_names_the_new_arms_apart_from_the_others():
    base = {"model": "Qwen/Qwen2.5-7B-Instruct", "dataset": "hotpotqa", "layout": "delegation_v2", "relay": "cache",
            "prompt_template": "v2_neutral_c", "max_new_tokens": 448, "few_shot": 0}
    names = {arm: make_plan(dict(base, arm=arm)).config_name
             for arm in ("real", "real_prefix", "real_context", "real_sinks_only", "real_top10_ctx")}
    assert len(set(names.values())) == 5 and names["real_sinks_only"] == "delegation_v2_cache_real_sinks_only"


def test_session_refuses_the_new_options_outside_the_kv_real_arm_and_combinations():
    for opt in ("splice_sinks_only", "splice_top_ctx"):
        with pytest.raises(ValueError, match="real arm only"):
            make_session(return_channel="text", **{opt: True})
        with pytest.raises(ValueError, match="real arm only"):
            make_session(causal_audit_mode="zeroed", **{opt: True})
    with pytest.raises(ValueError, match="exclude each other"):
        make_session(splice_sinks_only=True, splice_top_ctx=True)
    with pytest.raises(ValueError, match="exclude each other"):
        make_session(splice_prefix=True, splice_sinks_only=True)
    with pytest.raises(ValueError, match="exclude each other"):
        make_session(splice_context=True, splice_top_ctx=True)


# ── a scripted session ──────────────────────────────────────────────────────

def relayed(monkeypatch, **options):
    script_root(monkeypatch)
    result = make_session(record_trace=True, cue_variant="none", fix_d10=True, **options).run("Where?", PASSAGES)
    return [log["splice"] for log in result.audit_logs if "splice" in log]


def test_every_splice_logs_how_many_cache_tokens_it_relays(monkeypatch):
    real = relayed(monkeypatch)
    prefix = relayed(monkeypatch, splice_prefix=True)
    context = relayed(monkeypatch, splice_context=True)
    assert real and prefix and context
    r, p, c = real[0], prefix[0], context[0]
    assert r["relayed_tokens"] == r["answer_kept"] == r["child_cache_len"] - r["prompt_len"] and r["context_kept"] == 0
    assert p["relayed_tokens"] == p["child_cache_len"] and p["context_kept"] == p["prompt_len"]
    assert c["relayed_tokens"] == c["context_kept"] == c["prompt_len"] and c["answer_kept"] == 0


def test_sinks_only_relays_eight_context_tokens_plus_the_answer(monkeypatch):
    real, sinks = relayed(monkeypatch)[0], relayed(monkeypatch, splice_sinks_only=True)[0]
    assert sinks["context_kept"] == min(SINK_TOKENS, sinks["prompt_len"])
    assert sinks["answer_kept"] == real["answer_kept"]
    assert sinks["relayed_tokens"] == real["relayed_tokens"] + sinks["context_kept"]


def test_top10_relays_the_sinks_the_top_tenth_and_the_answer(monkeypatch):
    sinks, top = relayed(monkeypatch, splice_sinks_only=True)[0], relayed(monkeypatch, splice_top_ctx=True)[0]
    plen = top["prompt_len"]
    n_top = min(plen - min(SINK_TOKENS, plen), math.ceil(0.10 * plen))
    assert top["context_kept"] == min(SINK_TOKENS, plen) + n_top
    assert top["answer_kept"] == sinks["answer_kept"]
    assert top["relayed_tokens"] >= sinks["relayed_tokens"]


def test_the_new_splices_run_end_to_end_and_leave_the_session_model_in_its_attention_mode(monkeypatch):
    script_root(monkeypatch)
    session = make_session(record_trace=True, cue_variant="none", fix_d10=True, splice_top_ctx=True)
    before = session.model.config._attn_implementation
    result = session.run("Where?", PASSAGES)
    assert result.llm_query_calls >= 1 and session.model.config._attn_implementation == before
