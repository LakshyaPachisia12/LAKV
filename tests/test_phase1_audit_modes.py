"""
Phase 1 audit infrastructure (2026-11-25 reassessment, docs/reassessment/).

Covers: the new modes (mismatched_natural, real_zero_tail, real_pos_gap,
real_manual_decode), the balanced donor schedule, legacy reproducibility,
logging, prompt variants, fan-in merge geometry and the RLM splice start.

The last group runs the REAL LAKVPipeline end-to-end on CPU with a tiny
randomly initialised Qwen2 model (Qwen tokenizer from the local HF cache)
and records every forward() call, to check positions and cache lengths as
actually executed, not as intended.

    pytest tests/test_phase1_audit_modes.py -v
"""

import os
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lakv.causal_audit import (
    KVAuditPool, apply_causal_audit, append_zero_tail, build_donor_schedule,
    resize_info, _match_seq_len,
)


def _kv(seq_len=10, n_layers=2, heads=2, dim=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple((torch.randn(1, heads, seq_len, dim, generator=g),
                  torch.randn(1, heads, seq_len, dim, generator=g)) for _ in range(n_layers))


# ─── substitutions ────────────────────────────────────────────────────────────

def test_mismatched_natural_keeps_donor_length_and_content():
    pool = KVAuditPool()
    donor = _kv(7, seed=1)
    pool.add(2, "d", donor, question_text="donor q", prompt_len=3)
    real = _kv(12, seed=2)
    out, log = apply_causal_audit("mismatched_natural", real, 2, "q", pool=pool)
    assert out[0][0].shape[2] == 7
    for (k, v), (dk, dv) in zip(out, donor):
        assert torch.equal(k, dk) and torch.equal(v, dv)
    assert log["resize_op"] == "none" and log["pad_tokens"] == 0 and log["trunc_tokens"] == 0
    assert log["real_len"] == 12 and log["injected_len"] == 7 and log["donor_len"] == 7
    assert log["length_diff"] == -5 and log["donor_key"] == "d" and log["donor_prompt_len"] == 3
    assert log["donor_question"] == "donor q"


def test_mismatched_natural_contains_no_zero_slots():
    pool = KVAuditPool()
    pool.add(1, "d", _kv(5, seed=3))
    out, _ = apply_causal_audit("mismatched_natural", _kv(40, seed=4), 1, "q", pool=pool)
    for k, v in out:
        assert not torch.any(torch.all(k == 0, dim=-1))  # no all-zero key row


def test_legacy_mismatched_logs_pad_and_truncate_amounts():
    pool = KVAuditPool()
    pool.add(1, "short", _kv(4, seed=5))
    _, log = apply_causal_audit("mismatched", _kv(10, seed=6), 1, "q", pool=pool)
    assert log["resize_op"] == "pad" and log["pad_tokens"] == 6 and log["injected_len"] == 10
    pool2 = KVAuditPool()
    pool2.add(1, "long", _kv(15, seed=7))
    _, log2 = apply_causal_audit("mismatched", _kv(10, seed=8), 1, "q", pool=pool2)
    assert log2["resize_op"] == "truncate" and log2["trunc_tokens"] == 5


def test_legacy_mismatched_output_unchanged_by_refactor():
    """Same tensors as the pre-2026-11-25 construction: _match_seq_len of the donor."""
    pool = KVAuditPool()
    donor = _kv(6, seed=9)
    pool.add(1, "d", donor)
    real = _kv(9, seed=10)
    out, _ = apply_causal_audit("mismatched", real, 1, "q", pool=pool)
    for (k, v), (dk, dv) in zip(out, donor):
        assert torch.equal(k, _match_seq_len(dk, real[0][0].shape)[0])
        assert torch.equal(v, _match_seq_len(dv, real[0][0].shape)[0])


def test_legacy_rng_draw_sequence_is_unchanged():
    """The legacy donor choice must consume the RNG exactly as before
    (rng.choice over eligible entries in pool order), so seed-0 runs reproduce."""
    pool = KVAuditPool()
    keys = [f"k{i}" for i in range(20)]
    for i, k in enumerate(keys):
        pool.add(2, k, _kv(3, seed=i))
    rng_new, rng_old = random.Random(0), random.Random(0)
    for step in range(50):
        excl = keys[step % 20]
        got = pool.sample_entry(2, excl, rng=rng_new).question_key
        expected = rng_old.choice([k for k in keys if k != excl])
        assert got == expected


def test_real_zero_tail_appends_exact_zero_block():
    real = _kv(8, seed=11)
    out, log = apply_causal_audit("real_zero_tail", real, 2, "q", pad_len=5)
    for (k, v), (rk, rv) in zip(out, real):
        assert k.shape[2] == 13
        assert torch.equal(k[:, :, :8], rk) and torch.equal(v[:, :, :8], rv)
        assert torch.all(k[:, :, 8:] == 0) and torch.all(v[:, :, 8:] == 0)
    assert log["injected_len"] == 13 and log["pad_tokens"] == 5 and log["real_len"] == 8


def test_append_zero_tail_zero_is_identity_and_negative_rejected():
    real = _kv(4)
    assert append_zero_tail(real, 0) is real
    with pytest.raises(ValueError):
        append_zero_tail(real, -1)


def test_pos_gap_and_manual_decode_return_real_cache_unchanged():
    real = _kv(6, seed=12)
    out, log = apply_causal_audit("real_pos_gap", real, 2, "q", gap_len=77)
    assert out is real and log["position_gap"] == 77 and log["force_manual_decode"]
    out2, log2 = apply_causal_audit("real_manual_decode", real, 2, "q")
    assert out2 is real and log2["position_gap"] == 0 and log2["force_manual_decode"]


def test_resize_info():
    assert resize_info(3, 5) == {"resize_op": "pad", "pad_tokens": 2, "trunc_tokens": 0}
    assert resize_info(9, 5) == {"resize_op": "truncate", "pad_tokens": 0, "trunc_tokens": 4}
    assert resize_info(5, 5)["resize_op"] == "none"


# ─── scheduled donors ─────────────────────────────────────────────────────────

def test_scheduled_donor_is_used_and_validated():
    pool = KVAuditPool()
    for k in ("a", "b", "c"):
        pool.add(1, k, _kv(3, seed=ord(k)))
    _, log = apply_causal_audit("mismatched_natural", _kv(3), 1, "q", pool=pool, donor_key="b")
    assert log["donor_key"] == "b"
    with pytest.raises(KeyError):
        apply_causal_audit("mismatched_natural", _kv(3), 1, "q", pool=pool, donor_key="zz")
    with pytest.raises(ValueError):
        apply_causal_audit("mismatched", _kv(3), 1, "b", pool=pool, donor_key="b")


def test_held_out_index_is_shared_across_hops():
    pool = KVAuditPool()
    for i, k in enumerate(["x", "y", "z"]):
        pool.add(1, k, _kv(2))
        pool.add(2, k, _kv(4))
    m = {(e["agent_idx"], e["question_key"]): e["held_out_index"] for e in pool.manifest()}
    assert m[(1, "y")] == m[(2, "y")] == 1
    assert pool.donor_keys() == ["x", "y", "z"]


def test_donor_schedule_properties():
    scored = [f"s{i}" for i in range(20)]
    donors = [f"d{j}" for j in range(20)]
    scheds = [build_donor_schedule(scored, donors, replicate=r, n_replicates=3, seed=0) for r in range(3)]
    for s in scored:  # an item's three donors are distinct
        assert len({sc[s] for sc in scheds}) == 3
    for sc in scheds:  # balance within a replicate: counts differ by <= 1
        counts = [list(sc.values()).count(d) for d in donors]
        assert max(counts) - min(counts) <= 1
    # deterministic, and seed changes the assignment
    assert scheds[0] == build_donor_schedule(scored, donors, replicate=0, seed=0)
    assert scheds[0] != build_donor_schedule(scored, donors, replicate=0, seed=1)


def test_donor_schedule_balance_when_items_exceed_donors():
    scored = [f"s{i}" for i in range(100)]
    donors = [f"d{j}" for j in range(30)]
    total = {}
    for r in range(3):
        for d in build_donor_schedule(scored, donors, replicate=r).values():
            total[d] = total.get(d, 0) + 1
    assert max(total.values()) - min(total.values()) <= 3  # 300 uses over 30 donors = 10 +- 1 per replicate


def test_donor_schedule_rejects_overlap_and_bad_args():
    with pytest.raises(ValueError):
        build_donor_schedule(["a", "b"], ["b", "c", "d"])
    with pytest.raises(ValueError):
        build_donor_schedule(["a"], ["b", "c"], n_replicates=3)
    with pytest.raises(ValueError):
        build_donor_schedule(["a"], ["b", "c", "d"], replicate=3)


# ─── text relay donors ────────────────────────────────────────────────────────

def test_text_pipeline_scheduled_donor_matches_kv_schedule():
    from lakv_v2.pipeline.text_agent import TextAgentPipeline, TextAgentPipelineConfig
    from lakv.anchor_table import question_key
    q = "Context:\n[A] a.\n\nQuestion: who?"
    pool = {0: [{"text": "R-x", "question_key": "x", "held_out_index": 0},
                {"text": "R-y", "question_key": "y", "held_out_index": 1}],
            1: [{"text": "V-x", "question_key": "x", "held_out_index": 0},
                {"text": "V-y", "question_key": "y", "held_out_index": 1}]}
    pipe = TextAgentPipeline(None, None, TextAgentPipelineConfig(dataset="hotpotqa", text_audit_mode="mismatched"),
                             device="cpu", text_pool=pool, donor_schedule={question_key(q): "y"})
    seen = []
    pipe._generate = lambda s, u, m, include_few_shot=False: (seen.append(u), "gen")[1]
    pipe.run(q)
    assert "R-y" in seen[1] and "V-y" in seen[2]
    assert [l["donor_key"] for l in pipe.last_run_audit_logs] == ["y", "y"]
    assert all(l["donor_assignment"] == "scheduled" for l in pipe.last_run_audit_logs)


def test_text_pipeline_legacy_draw_accepts_plain_and_dict_entries_identically():
    from lakv_v2.pipeline.text_agent import TextAgentPipeline, TextAgentPipelineConfig
    q = "Context:\n[A] a.\n\nQuestion: who?"
    plain = {0: ["a", "b", "c"], 1: ["d", "e", "f"]}
    dicts = {h: [{"text": t, "question_key": t} for t in lst] for h, lst in plain.items()}
    outs = []
    for pool in (plain, dicts):
        pipe = TextAgentPipeline(None, None, TextAgentPipelineConfig(dataset="hotpotqa", text_audit_mode="mismatched"),
                                 device="cpu", text_pool=pool)
        seen = []
        pipe._generate = lambda s, u, m, include_few_shot=False, _s=seen: (_s.append(u), "g")[1]
        for _ in range(4):
            pipe.run(q)
        outs.append(seen)
    assert outs[0] == outs[1]


# ─── evaluator wiring ─────────────────────────────────────────────────────────

def test_parse_config_variants():
    from lakv.evaluator import parse_config_variants, parse_audit_config_name
    p = parse_config_variants("A_neutral_nopass_audit_mismatched_natural__d2")
    assert p == {"base": "A", "pool_key": "A_neutral_nopass", "audit_mode": "mismatched_natural",
                 "nopass": True, "neutral": True, "replicate": 2,
                 "final_decode": "standard", "relay_weight": 1.0, "relay_weight_schedule": "fixed"}
    assert parse_config_variants("A_audit_mismatched")["audit_mode"] == "mismatched"
    assert parse_config_variants("A_audit_real_zero_tail")["audit_mode"] == "real_zero_tail"
    # historical names unchanged
    assert parse_audit_config_name("A_nopass_audit_mismatched") == ("A", "A_nopass", "mismatched", True)


def _bare_evaluator():
    from lakv.evaluator import Evaluator
    ev = Evaluator.__new__(Evaluator)
    ev.model, ev.tokenizer, ev.device = None, None, "cpu"
    return ev


def test_neutral_prompt_variant_wiring_for_text():
    from lakv.pipeline import PROMPT_SETS
    ev = _bare_evaluator()
    pipe, kind = ev._build_pipeline("text_agent_neutral_nopass_audit_dropped", None, dataset="hotpotqa")
    assert kind == "text" and pipe.config.system_prompts == PROMPT_SETS["hotpotqa_neutral"]
    assert pipe.config.receiver_sees_passages is False
    pipe2, _ = ev._build_pipeline("text_agent_audit_dropped", None, dataset="hotpotqa")
    assert pipe2.config.system_prompts == PROMPT_SETS["hotpotqa"]


def test_neutral_prompts_make_no_condition_specific_claims():
    from lakv.pipeline import PROMPT_SETS
    from lakv.recursive_pipeline import AGGREGATOR_SYSTEM_PROMPT_NEUTRAL
    texts = PROMPT_SETS["hotpotqa_neutral"][1:] + [AGGREGATOR_SYSTEM_PROMPT_NEUTRAL]
    for t in texts:
        low = t.lower()
        for claim in ("you have access", "you have the full", "you have findings",
                      "passages given", "copied from the context"):
            assert claim not in low, (claim, t)
    assert PROMPT_SETS["hotpotqa_neutral"][0] == PROMPT_SETS["hotpotqa"][0]


def test_replicate_suffix_rejected_outside_balanced_donor_modes():
    ev = _bare_evaluator()
    with pytest.raises(ValueError):
        ev._build_pipeline("text_agent_audit_dropped__d1", None, dataset="hotpotqa")
    with pytest.raises(ValueError):
        ev._build_pipeline("text_agent_audit_mismatched__d1", None, dataset="hotpotqa",
                           audit_pools={"text_agent": {0: ["a"], 1: ["b"]}})


def test_write_audit_design(tmp_path):
    import json
    from lakv.evaluator import Evaluator
    pool = KVAuditPool()
    pool.add(1, "d0", _kv(3), question_text="Q0")
    samples = [{"question": "S0"}, {"question": "S1"}]
    held = [{"question": "Q0"}]
    path = Evaluator._write_audit_design(tmp_path, {"A": pool, "text_agent": {0: [{"text": "t", "question_key": "d0"}]}},
                                         {0: {"a": "b"}}, samples, held, {"x": 1})
    d = json.loads(Path(path).read_text())
    assert d["params"] == {"x": 1} and d["donor_schedules"] == {"0": {"a": "b"}}
    assert d["pools"]["A"]["entries"][0]["seq_len"] == 3
    assert d["pools"]["text_agent"]["entries"][0]["text_chars"] == 1
    assert len(d["scored"]) == 2 and d["held_out"][0]["held_out_index"] == 0


# ─── fan-in and RLM ───────────────────────────────────────────────────────────

def test_fanin_merge_geometry_uses_actual_lengths():
    from lakv.recursive_pipeline import RecursiveKVPipeline
    g = RecursiveKVPipeline.merge_geometry([_kv(5), _kv(9), _kv(2)])
    assert [c["rope_shift"] for c in g["children"]] == [0, 5, 14]
    assert g["aggregator_position_start"] == 16


def test_rlm_splice_start():
    from lakv.rlm_repl_kv import RLMKVSession
    assert RLMKVSession.splice_start("mismatched", 40, {"donor_prompt_len": 25}) == 40
    assert RLMKVSession.splice_start("none", 40, {}) == 40
    assert RLMKVSession.splice_start("mismatched_natural", 40, {"donor_prompt_len": 25}) == 25
    with pytest.raises(ValueError):
        RLMKVSession.splice_start("mismatched_natural", 40, {"donor_prompt_len": None})


def test_hop_audit_mode_final_hop_only_for_phase1():
    from lakv.pipeline import LAKVPipeline
    for m in ("mismatched_natural", "real_zero_tail", "real_pos_gap", "real_manual_decode"):
        assert LAKVPipeline._hop_audit_mode(m, is_last=False) == "none"
        assert LAKVPipeline._hop_audit_mode(m, is_last=True) == m
    for m in ("mismatched", "zeroed", "random", "none"):
        assert LAKVPipeline._hop_audit_mode(m, is_last=False) == m


# ─── end-to-end positional semantics on a tiny real model (CPU) ───────────────

def _tiny_pipeline_factory():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    except Exception as e:  # tokenizer not cached
        pytest.skip(f"Qwen tokenizer not available offline: {e}")
    from lakv.pipeline import LAKVPipeline, PipelineConfig
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192,
                      tie_word_embeddings=True)
    model = Qwen2ForCausalLM(cfg).eval()
    model.generation_config.eos_token_id = tok.eos_token_id
    calls = []
    orig = model.forward

    def recording_forward(*a, **kw):
        pkv = kw.get("past_key_values")
        cache_len = pkv.get_seq_length() if pkv is not None else 0
        pos = kw.get("position_ids")
        ids = kw.get("input_ids")
        calls.append({"cache_len": int(cache_len), "n_in": int(ids.shape[1]) if ids is not None else None,
                      "pos0": int(pos[0, 0]) if pos is not None else None})
        return orig(*a, **kw)
    model.forward = recording_forward

    def make(mode="none", pool=None, record=None, schedule=None, pad=7, gap=11):
        pc = PipelineConfig(use_layer_selection=False, compression_mode="none", use_offset_correction=False,
                            reconstruction_strategy="zeros", dataset="hotpotqa",
                            intermediate_max_new_tokens=6, final_max_new_tokens=5)
        pc.causal_audit_mode, pc.audit_pad_len, pc.audit_gap_len = mode, pad, gap
        return LAKVPipeline(model, tok, pc, device="cpu", audit_pool=pool,
                            record_audit_pool=record, donor_schedule=schedule)
    return make, calls


Q1 = "Context:\n[A] Alpha was written by Bob.\n\nQuestion: Who wrote Alpha?"
Q2 = "Context:\n[B] Beta is a long passage about rivers, lakes and many other things.\n\nQuestion: What is Beta about?"


def _final_prime(calls, receiver_prompt_len):
    """The first forward() of the final hop: the multi-token prime over the receiver prompt."""
    primes = [c for c in calls if c["n_in"] == receiver_prompt_len and c["cache_len"] > 0]
    return primes[-1]


def test_e2e_real_zero_tail_positions_and_lengths():
    make, calls = _tiny_pipeline_factory()
    base = make("none"); base.run(Q1)
    real_len = base.last_run_hop_logs[-1]["injected_len"]
    calls.clear()
    p = make("real_zero_tail", pad=7)
    p.run(Q1)
    h1, h2 = p.last_run_hop_logs
    assert h1["mode"] == "none" and h1["injected_len"] == h1["real_len"]       # hop 1 untouched
    assert h2["mode"] == "real_zero_tail" and h2["real_len"] == real_len
    assert h2["injected_len"] == real_len + 7 and h2["position_start"] == real_len + 7
    prime = _final_prime(calls, h2["receiver_prompt_len"])
    assert prime["cache_len"] == real_len + 7 and prime["pos0"] == real_len + 7
    assert h2["decode_path"] == "prime_then_generate"


def test_e2e_real_pos_gap_positions_and_no_zeros():
    make, calls = _tiny_pipeline_factory()
    p = make("real_pos_gap", gap=11)
    p.run(Q1)
    h2 = p.last_run_hop_logs[-1]
    assert h2["injected_len"] == h2["real_len"] and h2["position_offset"] == 11
    assert h2["position_start"] == h2["real_len"] + 11 and h2["decode_path"] == "manual_loop"
    prime = _final_prime(calls, h2["receiver_prompt_len"])
    assert prime["cache_len"] == h2["real_len"] and prime["pos0"] == h2["real_len"] + 11
    # decode steps continue contiguously after the gap
    after = calls[calls.index(prime) + 1:]
    assert all(c["n_in"] == 1 for c in after)
    assert [c["pos0"] for c in after] == list(range(prime["pos0"] + h2["receiver_prompt_len"],
                                                    prime["pos0"] + h2["receiver_prompt_len"] + len(after)))


def test_e2e_manual_decode_control_matches_real_output():
    """The code-path control: forcing the manual decode loop at offset 0 must
    reproduce the real condition's answer exactly (greedy). If this ever fails,
    real_pos_gap's effect is confounded with the decode path."""
    make, _ = _tiny_pipeline_factory()
    for q in (Q1, Q2):
        a = make("none").run(q).answer
        b = make("real_manual_decode").run(q).answer
        assert a == b
        assert make("real_pos_gap", gap=0).run(q).answer == a


def test_e2e_mismatched_natural_uses_donor_full_length_and_schedule():
    from lakv.anchor_table import question_key
    make, calls = _tiny_pipeline_factory()
    pool = KVAuditPool()
    make("none", record=pool).run(Q2)          # held-out donor
    donor_len = pool.manifest()[-1]["seq_len"]
    p = make("mismatched_natural", pool=pool, schedule={question_key(Q1): question_key(Q2)})
    calls.clear()
    p.run(Q1)
    h1, h2 = p.last_run_hop_logs
    assert h1["mode"] == "none"
    assert h2["injected_len"] == donor_len and h2["position_start"] == donor_len
    assert h2["resize_op"] == "none" and h2["donor_key"] == question_key(Q2)
    assert h2["donor_assignment"] == "scheduled"
    prime = _final_prime(calls, h2["receiver_prompt_len"])
    assert prime["cache_len"] == donor_len and prime["pos0"] == donor_len


def test_e2e_legacy_mismatched_still_resizes_every_hop():
    make, _ = _tiny_pipeline_factory()
    pool = KVAuditPool()
    make("none", record=pool).run(Q2)
    p = make("mismatched", pool=pool)
    p.run(Q1)
    assert [h["mode"] for h in p.last_run_hop_logs] == ["mismatched", "mismatched"]
    for h in p.last_run_hop_logs:
        assert h["injected_len"] == h["real_len"]            # legacy: forced to the real length
        assert h["resize_op"] in ("pad", "truncate", "none")
        assert h["donor_assignment"] == "legacy_rng"


def test_e2e_dropped_logs_no_injection():
    make, _ = _tiny_pipeline_factory()
    p = make("dropped")
    p.run(Q1)
    for h in p.last_run_hop_logs:
        assert h["mode"] == "dropped" and not h["injected"] and h["position_start"] == 0
        assert h["decode_path"] == "generate_no_cache"
