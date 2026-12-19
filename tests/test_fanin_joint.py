"""Experiment 1 (RESULTS_LOG R-094): the joint-stream fan-in arms (lakv/fanin_joint.py).

CPU only, tiny random-weight model. What is checked:
- the pure helpers (positions, masks, hidden spans);
- the two GATES: block-diagonal + contiguous positions reproduces merge_concat, block-diagonal + right-aligned positions
  reproduces merge_right_aligned (first-token logits to float tolerance, generated ids exactly). Everything else in the
  decomposition is only meaningful if these hold;
- the shared sink and the hidden child sinks change the logits, and the hidden slots really get zero attention weight;
- the harness registers the arms, runs them from the real arm's log, and the names match JOINT_LAYOUTS.
"""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from harness.fanin_arms import JOINT_ARMS, fanin_arm  # noqa: E402
from lakv.fanin_joint import (  # noqa: E402
    JOINT_LAYOUTS,
    JointLayout,
    additive_mask,
    child_bounds,
    hidden_slots,
    joint_allowed,
    joint_position_ids,
    stream_attention_override,
)
from lakv.protocol import relayed_turn_ids  # noqa: E402
from test_fanin_v2 import make_pipe, passages, question  # noqa: E402
from test_fanin_runner import context, run_results  # noqa: E402,F401  (pytest fixture)


# ── pure helpers ────────────────────────────────────────────────────────────

def test_arm_names_match_layouts():
    assert set(JOINT_ARMS) == set(JOINT_LAYOUTS)


def test_child_bounds_and_hidden_slots():
    assert child_bounds([3, 5, 2]) == [(0, 3), (3, 8), (8, 10)]
    assert hidden_slots([3, 5, 2], 2) == [(3, 5), (8, 10)]
    assert hidden_slots([3, 5, 1], 4) == [(3, 7), (8, 9)]      # clipped to the child's length
    assert hidden_slots([3, 5], 0) == []
    with pytest.raises(ValueError):
        child_bounds([3, 0])


def test_joint_positions():
    assert joint_position_ids([3, 2], 2, "contiguous").tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert joint_position_ids([3, 2], 2, "right_aligned").tolist() == [2, 3, 4, 3, 4, 5, 6]
    with pytest.raises(ValueError):
        joint_position_ids([3, 2], 2, "diagonal")


def test_full_context_layouts():
    allowed = joint_allowed([3, 2], 2, JOINT_LAYOUTS["fanin_joint_ctx"])
    assert allowed.equal(torch.tril(torch.ones(7, 7, dtype=torch.bool)))            # plain causal over the whole stream
    assert joint_position_ids([3, 2], 2, "right_aligned").tolist() == [2, 3, 4, 3, 4, 5, 6]
    assert JOINT_LAYOUTS["fanin_joint_ra_ctx"].positions == "right_aligned" and JOINT_LAYOUTS["fanin_joint_ra_ctx"].full_context
    with pytest.raises(ValueError):
        JointLayout("contiguous", full_context=True, shared_sink=2)


def test_layout_validation():
    with pytest.raises(ValueError):
        JointLayout("diagonal")
    with pytest.raises(ValueError):
        JointLayout("contiguous", shared_sink=-1)
    with pytest.raises(ValueError):
        JointLayout("right_aligned", shared_sink=4)


def test_block_diagonal_mask():
    allowed = joint_allowed([3, 2], 2, JointLayout("contiguous"))
    assert allowed.shape == (7, 7)
    assert not allowed[3:5, :3].any()                       # child 1 never sees child 0
    assert allowed[3, 3] and not allowed[3, 4] and allowed[4, 3] and allowed[4, 4]
    assert allowed[:3, :3].equal(torch.tril(torch.ones(3, 3, dtype=torch.bool)))
    assert allowed[5:, :].equal(torch.tril(torch.ones(7, 7, dtype=torch.bool))[5:, :])   # prompt: full causal


def test_shared_sink_lets_later_children_see_the_first_slots_only():
    allowed = joint_allowed([5, 4], 1, JointLayout("contiguous", shared_sink=2))
    assert allowed[5:9, :2].all() and not allowed[5:9, 2:5].any()
    assert not allowed[:5, 5:].any()


def test_hidden_child_sinks_only_hide_from_the_aggregator():
    allowed = joint_allowed([5, 4], 2, JointLayout("right_aligned", hide_child_sinks=2))
    assert not allowed[9:, 5:7].any() and allowed[9:, 7:9].any()
    assert allowed[9:, :5].any()
    assert allowed[5, 5] and allowed[6, 5] and allowed[6, 6]           # child 1 still sees its own sink


def test_additive_mask_is_zero_where_allowed():
    allowed = joint_allowed([2, 2], 1, JointLayout())
    mask = additive_mask(allowed, torch.float32)
    assert mask.shape == (1, 1, 5, 5)
    assert (mask[0, 0][allowed] == 0).all() and (mask[0, 0][~allowed] < -1e30).all()


# ── the gates on a tiny model ───────────────────────────────────────────────

SHARPEN = 16.0
GATE_ATOL = 1e-4


def sharp_pipe(**kwargs):
    """make_pipe() with the query and key projections scaled up, so attention is peaky and what a token reads from
    OTHER children actually reaches the last logit. On the default random weights full causal attention differs from
    merge_concat by only 5e-5 at the last position, below any tolerance a gate could use. At this scale the gap is
    ~9e-4, against ~2e-6 for the gates (tests/test_fanin_joint.py::test_the_gates_have_teeth...)."""
    pipe = make_pipe(**kwargs)
    with torch.no_grad():
        for module in pipe.model.modules():
            if hasattr(module, "q_proj") and hasattr(module, "k_proj"):
                module.q_proj.weight.mul_(SHARPEN)
                module.k_proj.weight.mul_(SHARPEN)
    return pipe

def saved(pipe, index=0):
    real = pipe.run(question(index), passages(index))
    return real, real.agents[:2]


@pytest.mark.parametrize("index", [0, 1, 2])
def test_gate_block_diagonal_contiguous_reproduces_merge_concat(index):
    pipe = sharp_pipe()
    real, children = saved(pipe, index)
    merged = pipe.run_merge_from_saved(question(index), children, "concat")
    joint = pipe.run_from_stream_joint(question(index), children, JOINT_LAYOUTS["fanin_joint_concat"])
    assert joint.agents[2]["gen_ids"] == merged.agents[2]["gen_ids"] == real.agents[2]["gen_ids"]
    assert joint.answer == merged.answer


@pytest.mark.parametrize("index", [0, 1, 2])
def test_gate_block_diagonal_right_aligned_reproduces_merge_right_aligned(index):
    pipe = sharp_pipe()
    _real, children = saved(pipe, index)
    merged = pipe.run_merge_from_saved(question(index), children, "right_aligned")
    joint = pipe.run_from_stream_joint(question(index), children, JOINT_LAYOUTS["fanin_joint_ra"])
    assert joint.agents[2]["gen_ids"] == merged.agents[2]["gen_ids"]


def stream_logits(pipe, children, layout, index=0):
    """First-token logits of the joint arm, by running the same prefill the arm runs."""
    whole, prompt = pipe.stream_ids(question(index), children)
    lengths = [len(relayed_turn_ids(c["prompt_ids"], c["gen_ids"], pipe._eos_ids, pipe.tokenizer.eos_token_id))
               for c in children]
    allowed = joint_allowed(lengths, int(prompt.shape[1]), layout)
    hidden = hidden_slots(lengths, layout.hide_child_sinks)
    pos = joint_position_ids(lengths, int(prompt.shape[1]), layout.positions).unsqueeze(0)
    from transformers import DynamicCache
    with stream_attention_override(pipe.model, allowed, hidden), torch.no_grad():
        out = pipe.model(input_ids=whole, past_key_values=DynamicCache(), position_ids=pos,
                         attention_mask=torch.ones_like(whole), use_cache=True)
    return out.logits[0, -1]


def merged_first_logits(pipe, children, strategy, index=0):
    from transformers import DynamicCache  # noqa: F401
    captured = {}
    original = pipe._decode_primed

    def spy(input_ids, kv_tuple, max_new_tokens, capture_confidence):
        cache = pipe._to_dynamic_cache(kv_tuple)
        length = int(kv_tuple[0][0].shape[2])
        position_ids = torch.arange(length, length + input_ids.shape[1]).unsqueeze(0)
        with torch.no_grad():
            captured["logits"] = pipe.model(input_ids=input_ids, past_key_values=cache, position_ids=position_ids,
                                            use_cache=True).logits[0, -1].clone()
        return original(input_ids, kv_tuple, max_new_tokens, capture_confidence)

    pipe._decode_primed = spy
    try:
        pipe.run_merge_from_saved(question(index), children, strategy)
    finally:
        pipe._decode_primed = original
    return captured["logits"]


@pytest.mark.parametrize("strategy,arm", [("concat", "fanin_joint_concat"), ("right_aligned", "fanin_joint_ra")])
def test_gate_logits_match_the_rebuilt_cache_merge_to_float_tolerance(strategy, arm):
    pipe = sharp_pipe()
    _real, children = saved(pipe)
    joint = stream_logits(pipe, children, JOINT_LAYOUTS[arm])
    merged = merged_first_logits(pipe, children, strategy)
    assert torch.allclose(joint, merged, atol=GATE_ATOL, rtol=0), float((joint - merged).abs().max())


def test_the_gates_have_teeth_full_causal_attention_is_not_merge_concat():
    """If block-diagonal and full causal gave the same logits the gate above would prove nothing."""
    pipe = sharp_pipe()
    _real, children = saved(pipe)
    full = stream_logits(pipe, children, JointLayout())            # block-diagonal (the layout default)
    whole, _prompt = pipe.stream_ids(question(0), children)
    with torch.no_grad():
        causal = pipe.model(input_ids=whole, use_cache=True).logits[0, -1]   # fanin_text_ids: full causal, one pass
    merged = merged_first_logits(pipe, children, "concat")
    assert not torch.allclose(causal, merged, atol=GATE_ATOL, rtol=0)
    assert torch.allclose(full, merged, atol=GATE_ATOL, rtol=0)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_gate_full_context_reproduces_fanin_text_ids_exactly(index):
    """fanin_joint_ctx goes through the custom mask and positions; it must still be the plain text-ids arm."""
    pipe = sharp_pipe()
    _real, children = saved(pipe, index)
    text = pipe.run_from_stream(question(index), children)
    joint = pipe.run_from_stream_joint(question(index), children, JOINT_LAYOUTS["fanin_joint_ctx"])
    assert joint.agents[2]["gen_ids"] == text.agents[2]["gen_ids"]
    whole, prompt = pipe.stream_ids(question(index), children)
    lengths = [len(relayed_turn_ids(c["prompt_ids"], c["gen_ids"], pipe._eos_ids, pipe.tokenizer.eos_token_id))
               for c in children]
    layout = JOINT_LAYOUTS["fanin_joint_ctx"]
    from transformers import DynamicCache
    pos = joint_position_ids(lengths, int(prompt.shape[1]), "contiguous").unsqueeze(0)
    allowed = joint_allowed(lengths, int(prompt.shape[1]), layout)
    with stream_attention_override(pipe.model, allowed, []), torch.no_grad():
        ours = pipe.model(input_ids=whole, past_key_values=DynamicCache(), position_ids=pos,
                          attention_mask=torch.ones_like(whole), use_cache=True).logits[0, -1]
    with torch.no_grad():
        plain = pipe.model(input_ids=whole, use_cache=True).logits[0, -1]
    assert torch.allclose(ours, plain, atol=GATE_ATOL, rtol=0)


def test_each_factor_changes_the_logits():
    pipe = sharp_pipe()
    _real, children = saved(pipe)
    base = stream_logits(pipe, children, JOINT_LAYOUTS["fanin_joint_concat"])
    for arm in ("fanin_joint_ra", "fanin_joint_sink4", "fanin_joint_ra_nosink4", "fanin_joint_ra_nosink1",
                "fanin_joint_ra_ctx"):
        other = stream_logits(pipe, children, JOINT_LAYOUTS[arm])
        assert not torch.allclose(base, other, atol=1e-5), arm
    ra = stream_logits(pipe, children, JOINT_LAYOUTS["fanin_joint_ra"])
    assert not torch.allclose(ra, stream_logits(pipe, children, JOINT_LAYOUTS["fanin_joint_ra_nosink4"]), atol=1e-5)
    assert not torch.allclose(stream_logits(pipe, children, JOINT_LAYOUTS["fanin_joint_ra_nosink1"]),
                              stream_logits(pipe, children, JOINT_LAYOUTS["fanin_joint_ra_nosink4"]), atol=1e-6)


def test_hidden_slots_get_zero_attention_from_the_aggregator_and_nothing_else_does():
    """Eager attention weights of the last prompt token: zero on the hidden spans, positive elsewhere in the stream."""
    pipe = sharp_pipe()
    _real, children = saved(pipe)
    pipe.model.config._attn_implementation = "eager"
    for module in pipe.model.modules():
        if hasattr(module, "config"):
            module.config._attn_implementation = "eager"
    layout = JOINT_LAYOUTS["fanin_joint_ra_nosink4"]
    whole, prompt = pipe.stream_ids(question(0), children)
    lengths = [len(relayed_turn_ids(c["prompt_ids"], c["gen_ids"], pipe._eos_ids, pipe.tokenizer.eos_token_id))
               for c in children]
    allowed = joint_allowed(lengths, int(prompt.shape[1]), layout)
    hidden = hidden_slots(lengths, layout.hide_child_sinks)
    pos = joint_position_ids(lengths, int(prompt.shape[1]), layout.positions).unsqueeze(0)
    from transformers import DynamicCache
    with stream_attention_override(pipe.model, allowed, hidden), torch.no_grad():
        out = pipe.model(input_ids=whole, past_key_values=DynamicCache(), position_ids=pos,
                         attention_mask=torch.ones_like(whole), use_cache=True, output_attentions=True)
    assert out.attentions and out.attentions[0] is not None
    for layer in out.attentions:
        last = layer[0, :, -1, :]                                  # [heads, keys]
        for s, e in hidden:
            assert float(last[:, s:e].abs().max()) == 0.0
        visible = [i for i in range(last.shape[1]) if not any(s <= i < e for s, e in hidden)]
        assert float(last[:, visible].sum(dim=1).min()) == pytest.approx(1.0, abs=1e-4)
        # child 1 still attends to its own first slot (it keeps its sink; only the aggregator is blocked)
        assert float(layer[0, :, lengths[0] + 1, lengths[0]].min()) > 0.0


def test_the_mask_fires_once_on_the_prefill_and_on_every_decode_step():
    pipe = sharp_pipe(stop_step=None, budget=6)
    _real, children = saved(pipe)
    out = pipe.run_from_stream_joint(question(0), children, JOINT_LAYOUTS["fanin_joint_ra_nosink4"])
    log = out.audit_logs[0]
    assert log["mode"] == "joint_stream" and log["positions"] == "right_aligned"
    assert log["hide_child_sinks"] == 4 and len(log["hidden_slots"]) == 1
    assert log["decode_forwards_masked"] >= 1
    assert sum(log["child_lens"]) + log["prompt_len"] == len(out.agents[2]["prompt_ids"])


def test_override_restores_the_model():
    pipe = sharp_pipe()
    _real, children = saved(pipe)
    before = stream_logits(pipe, children, JointLayout())
    stream_logits(pipe, children, JOINT_LAYOUTS["fanin_joint_ra_nosink4"])
    assert not any(m._forward_pre_hooks for m in pipe.model.modules())
    again = stream_logits(pipe, children, JointLayout())
    assert torch.equal(before, again)


def test_a_stream_of_the_wrong_length_is_refused():
    pipe = sharp_pipe()
    _real, children = saved(pipe)
    allowed = joint_allowed([2, 2], 1, JointLayout())            # 5 slots, the stream has more
    from transformers import DynamicCache
    whole, _ = pipe.stream_ids(question(0), children)
    with stream_attention_override(pipe.model, allowed, []), pytest.raises(RuntimeError, match="expected 5"):
        pipe.model(input_ids=whole, past_key_values=DynamicCache(), use_cache=True)


# ── harness ─────────────────────────────────────────────────────────────────

def test_joint_arms_are_kv_arms_on_saved_children_with_no_donor():
    for arm in JOINT_ARMS:
        spec = fanin_arm(arm, "cache")
        assert spec.joint == arm and spec.uses_saved_children and not spec.needs_donor_pool
        assert spec.merge is None and not spec.token_stream


def test_joint_arms_run_through_the_harness_from_the_real_arm_log(context):
    with pytest.raises(RuntimeError, match="run the real arm first"):
        run_results(context, [0, 1], arm="fanin_joint_concat")
    run_results(context, [0, 1, 2], arm="real")
    run_results(context, [0, 1, 2], arm="merge_concat")
    for arm in JOINT_ARMS:
        run_results(context, [0, 1, 2], arm=arm)


# ── arm B: the sink-stripped right-aligned cache merge ──────────────────────

def test_nosink_merge_arms_are_right_aligned_merges_with_hidden_sinks():
    from harness.fanin_arms import MERGE_NOSINK_ARMS
    for arm, h in MERGE_NOSINK_ARMS.items():
        spec = fanin_arm(arm, "cache")
        assert spec.merge == "right_aligned" and spec.hide_sinks == h and spec.uses_saved_children


def test_hide_zero_sinks_is_exactly_right_aligned():
    pipe = sharp_pipe()
    _real, children = saved(pipe)
    plain = pipe.run_merge_from_saved(question(0), children, "right_aligned")
    zero = pipe.run_merge_from_saved(question(0), children, "right_aligned", hide_child_sinks=0)
    assert zero.agents[2]["gen_ids"] == plain.agents[2]["gen_ids"]
    assert "hide_child_sinks" not in zero.audit_logs[0]


def test_hiding_child_sinks_changes_the_aggregator_and_logs_the_spans():
    pipe = sharp_pipe()
    _real, children = saved(pipe)
    plain = merged_first_logits(pipe, children, "right_aligned")
    original = pipe.run_merge_from_saved

    def hidden(*a, **kw):
        return original(*a, hide_child_sinks=4, **kw)

    pipe.run_merge_from_saved = hidden
    try:
        masked = merged_first_logits(pipe, children, "right_aligned")
    finally:
        pipe.run_merge_from_saved = original
    assert not torch.allclose(plain, masked, atol=GATE_ATOL, rtol=0)
    out = pipe.run_merge_from_saved(question(0), children, "right_aligned", hide_child_sinks=4)
    log = out.audit_logs[0]
    lens = log["child_cache_lens"]
    assert log["hide_child_sinks"] == 4 and log["hidden_slots"] == [[lens[0], lens[0] + 4]]


def test_cache_merge_with_hidden_sinks_equals_the_joint_pass_with_hidden_sinks():
    """Two routes to the same computation: rebuilt child caches + masked merge, vs one block-diagonal pass + the same
    hidden spans. Their agreement is a cross-check of both."""
    pipe = sharp_pipe()
    _real, children = saved(pipe)
    merged = pipe.run_merge_from_saved(question(0), children, "right_aligned", hide_child_sinks=4)
    joint = pipe.run_from_stream_joint(question(0), children, JOINT_LAYOUTS["fanin_joint_ra_nosink4"])
    assert merged.agents[2]["gen_ids"] == joint.agents[2]["gen_ids"]
    assert merged.audit_logs[0]["hidden_slots"] == joint.audit_logs[0]["hidden_slots"]


def test_nosink_arms_run_through_the_harness(context):
    run_results(context, [0, 1, 2], arm="real")
    for arm in ("merge_right_aligned_nosink1", "merge_right_aligned_nosink4"):
        run_results(context, [0, 1, 2], arm=arm)
