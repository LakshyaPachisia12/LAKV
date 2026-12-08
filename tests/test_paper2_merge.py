"""Paper 2 fan-in merge strategies (lakv/recursive_pipeline.py MERGE_STRATEGIES, docs/paper2/FRAMEWORK.md).

CPU only: the tiny random-weight model and fake template tokenizer of the other fan-in tests. What is checked:
- the pure helpers (right-aligned shifts, evidence slicing, block-bias spec);
- the replay that rebuilds a child's cache from its logged ids is bit-identical to the cache the child built;
- merge_concat on the saved children reproduces the real arm exactly (the correctness gate for every merge arm);
- each other strategy changes exactly what it says and nothing else;
- the harness runs the merge arms from the real arm's log, like fanin_text_ids.
"""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from harness.fanin_arms import MERGE_ARMS, fanin_arm  # noqa: E402
from harness.condition_plan import make_plan  # noqa: E402
from lakv.anchor_table import AnchorTable  # noqa: E402
from lakv.recursive_pipeline import (  # noqa: E402
    MERGE_STRATEGIES,
    RecursiveKVPipeline,
    block_bias_spans,
    left_aligned_extra_shifts,
    merge_extra_shifts,
    right_aligned_extra_shifts,
    right_gap_extra_shifts,
    slice_kv,
)
from test_fanin_v2 import make_pipe, passages, question  # noqa: E402
import test_fanin_runner as runner_tests  # noqa: E402
from test_fanin_runner import context, logged_rows, run_results  # noqa: E402,F401  (pytest fixture)


def random_kv(lengths, n_layers=2, heads=2, dim=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [tuple((torch.randn(1, heads, n, dim, generator=g), torch.randn(1, heads, n, dim, generator=g))
                  for _ in range(n_layers)) for n in lengths]


# ── pure helpers ────────────────────────────────────────────────────────────

def test_right_aligned_shifts_put_every_child_last_token_right_before_the_aggregator():
    lengths = [3, 5, 2]
    total = sum(lengths)
    extra = right_aligned_extra_shifts(lengths)
    cumulative = [0, 3, 8]
    for c, length in enumerate(lengths):
        start = cumulative[c] + extra[c]               # where merge_child_kv puts child c's local position 0
        assert start == total - length and start + length - 1 == total - 1


def test_left_aligned_shifts_give_every_child_the_same_start_and_end_the_longest_before_the_aggregator():
    lengths = [3, 5, 2]
    total = sum(lengths)
    extra = left_aligned_extra_shifts(lengths)
    cumulative = [0, 3, 8]
    starts = [cumulative[c] + extra[c] for c in range(3)]
    assert len(set(starts)) == 1 and starts[0] == total - max(lengths)
    assert max(starts[c] + lengths[c] - 1 for c in range(3)) == total - 1


def test_right_gap_moves_every_right_aligned_child_the_same_distance_further_away():
    lengths = [4, 6]
    aligned = right_aligned_extra_shifts(lengths)
    assert right_gap_extra_shifts(lengths, 0) == aligned
    assert right_gap_extra_shifts(lengths, 7) == [s - 7 for s in aligned]
    with pytest.raises(ValueError):
        right_gap_extra_shifts(lengths, -1)


def test_merge_extra_shifts_by_strategy():
    lengths = [4, 6]
    assert merge_extra_shifts("concat", lengths) is None
    assert merge_extra_shifts("block_bias", lengths, 2.0) is None
    assert merge_extra_shifts("right_aligned", lengths) == right_aligned_extra_shifts(lengths)
    assert merge_extra_shifts("left_aligned", lengths) == left_aligned_extra_shifts(lengths)
    assert merge_extra_shifts("right_gap", lengths, 500.0) == right_gap_extra_shifts(lengths, 500)


def test_right_gap_keeps_query_key_scores_of_right_aligned_up_to_the_gap():
    """RoPE scores depend only on distance: right_gap(g) keys equal right_aligned keys rotated back by g."""
    lengths = [4, 6]
    kvs = random_kv(lengths)
    theta = 1e6
    aligned = RecursiveKVPipeline.merge_child_kv(kvs, rope_theta=theta, extra_shifts=right_aligned_extra_shifts(lengths))
    gapped = RecursiveKVPipeline.merge_child_kv(kvs, rope_theta=theta, extra_shifts=right_gap_extra_shifts(lengths, 5))
    for layer in range(2):
        assert torch.allclose(gapped[layer][0], AnchorTable._rope_shift_k(aligned[layer][0], shift=-5, theta=theta),
                              atol=1e-4)
        assert torch.equal(gapped[layer][1], aligned[layer][1])


def test_right_aligned_merge_equals_rotating_each_child_by_total_minus_its_length():
    lengths = [4, 6]
    kvs = random_kv(lengths)
    theta = 1e6
    merged = RecursiveKVPipeline.merge_child_kv(kvs, rope_theta=theta, extra_shifts=right_aligned_extra_shifts(lengths))
    total = sum(lengths)
    for layer in range(2):
        expected = torch.cat([AnchorTable._rope_shift_k(kvs[c][layer][0], shift=total - lengths[c], theta=theta)
                              for c in range(2)], dim=2)
        assert torch.allclose(merged[layer][0], expected, atol=1e-5)
        assert torch.equal(merged[layer][1], torch.cat([kvs[0][layer][1], kvs[1][layer][1]], dim=2))


def test_slice_kv_keeps_the_first_slots_of_every_layer():
    kv = random_kv([7])[0]
    cut = slice_kv(kv, 4)
    assert all(k.shape[2] == 4 and v.shape[2] == 4 for k, v in cut)
    assert torch.equal(cut[1][0], kv[1][0][:, :, :4])


def test_block_bias_spans_cover_every_block_but_the_last_in_every_layer():
    assert block_bias_spans([3, 5], 2.0, 4) == {layer: (0, 3, 2.0) for layer in range(4)}
    assert block_bias_spans([3, 5, 2], 1.0, 1) == {0: (0, 8, 1.0)}
    assert block_bias_spans([3, 5], 0.0, 4) == {}
    assert block_bias_spans([5], 2.0, 4) == {}


# ── the pipeline on a tiny model ────────────────────────────────────────────

def real_run(pipe, index=0):
    return pipe.run(question(index), passages(index))


def test_replay_rebuilds_each_child_cache_bit_identically():
    pipe = make_pipe()
    turn = pipe._run_child_v2(question(0), passages(0)[:5])
    record = pipe._agent_record(0, "child", turn.prompt_ids, turn.gen_ids, turn.text, 0, 8)
    rebuilt = pipe.rebuild_child_kv(record)
    assert len(rebuilt) == len(turn.kv)
    for (k1, v1), (k2, v2) in zip(rebuilt, turn.kv):
        assert torch.equal(k1, k2) and torch.equal(v1, v2)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_merge_concat_reproduces_the_real_arm_exactly(index):
    pipe = make_pipe()
    real = real_run(pipe, index)
    merged = pipe.run_merge_from_saved(question(index), real.agents[:2], "concat")
    assert merged.answer == real.answer
    assert merged.agents[2]["prompt_ids"] == real.agents[2]["prompt_ids"]
    assert merged.agents[2]["gen_ids"] == real.agents[2]["gen_ids"]
    assert merged.agents[2]["relayed_cache_len"] == real.agents[2]["relayed_cache_len"]


def test_block_bias_zero_is_identical_to_concat():
    pipe = make_pipe()
    real = real_run(pipe)
    concat = pipe.run_merge_from_saved(question(0), real.agents[:2], "concat")
    zero = pipe.run_merge_from_saved(question(0), real.agents[:2], "block_bias", bias=0.0)
    assert zero.agents[2]["gen_ids"] == concat.agents[2]["gen_ids"]


def first_logits_under(pipe, children, strategy, bias=0.0):
    """The aggregator's first-token logits for a strategy (one forward, no decode), to see that it changes them."""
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
        pipe.run_merge_from_saved(question(0), children, strategy, bias=bias)
    finally:
        pipe._decode_primed = original
    return captured["logits"]


def test_right_aligned_keeps_the_prompt_and_slots_but_changes_the_positions():
    pipe = make_pipe()
    real = real_run(pipe)
    aligned = pipe.run_merge_from_saved(question(0), real.agents[:2], "right_aligned")
    assert aligned.agents[2]["prompt_ids"] == real.agents[2]["prompt_ids"]
    assert aligned.agents[2]["relayed_cache_len"] == real.agents[2]["relayed_cache_len"]
    log = aligned.audit_logs[0]
    assert log["strategy"] == "right_aligned" and log["extra_shifts"][0] == log["child_cache_lens"][1]
    assert not torch.equal(first_logits_under(pipe, real.agents[:2], "right_aligned"),
                           first_logits_under(pipe, real.agents[:2], "concat"))


def test_a_large_block_bias_changes_the_aggregators_logits():
    pipe = make_pipe()
    real = real_run(pipe)
    assert not torch.allclose(first_logits_under(pipe, real.agents[:2], "block_bias", bias=4.0),
                              first_logits_under(pipe, real.agents[:2], "concat"))


def test_reencode_writes_the_children_texts_after_the_full_cache():
    pipe = make_pipe()
    real = real_run(pipe)
    out = pipe.run_merge_from_saved(question(0), real.agents[:2], "reencode")
    prompt = out.agents[2]["prompt"]
    assert "Sub-agent 0:" in prompt and "Sub-agent 1:" in prompt
    assert len(out.agents[2]["prompt_ids"]) > len(real.agents[2]["prompt_ids"])
    assert out.agents[2]["relayed_cache_len"] == real.agents[2]["relayed_cache_len"]


def test_reencode_evidence_relays_only_the_childrens_prompts_as_cache():
    pipe = make_pipe()
    real = real_run(pipe)
    out = pipe.run_merge_from_saved(question(0), real.agents[:2], "reencode_evidence")
    prompt_lens = [len(child["prompt_ids"]) for child in real.agents[:2]]
    assert out.audit_logs[0]["child_cache_lens"] == prompt_lens
    assert out.agents[2]["relayed_cache_len"] == sum(prompt_lens) < real.agents[2]["relayed_cache_len"]
    assert "Sub-agent 0:" in out.agents[2]["prompt"]


def test_every_strategy_runs_and_logs_itself():
    pipe = make_pipe()
    real = real_run(pipe)
    for strategy in MERGE_STRATEGIES:
        out = pipe.run_merge_from_saved(question(0), real.agents[:2], strategy, bias=1.0)
        assert out.audit_logs[0]["mode"] == "merge" and out.audit_logs[0]["strategy"] == strategy
        assert len(out.agents) == 3


def test_unknown_strategy_and_missing_switches_are_refused():
    pipe = make_pipe()
    real = real_run(pipe)
    with pytest.raises(ValueError, match="unknown merge strategy"):
        pipe.run_merge_from_saved(question(0), real.agents[:2], "average")
    from lakv.protocol import ProtocolSwitches
    legacy = make_pipe(switches=ProtocolSwitches())
    with pytest.raises(ValueError, match="fix_d3"):
        legacy.run_merge_from_saved(question(0), real.agents[:2], "concat")


# ── harness ─────────────────────────────────────────────────────────────────

def test_merge_arms_are_kv_arms_on_saved_children_with_no_donor():
    for arm, (strategy, bias) in MERGE_ARMS.items():
        spec = fanin_arm(arm, "cache")
        assert spec.merge == strategy and spec.merge_bias == bias
        assert spec.uses_saved_children and not spec.needs_donor_pool and spec.audit_mode == "none"
        assert strategy in MERGE_STRATEGIES
    assert fanin_arm("fanin_text_ids", "cache").uses_saved_children
    assert not fanin_arm("real", "cache").uses_saved_children
    plan = make_plan(runner_tests.params(arm="merge_bias_b2"))
    assert plan.config_name == "fanin_cache_merge_bias_b2"


def test_merge_concat_through_the_harness_matches_the_real_arm_row_by_row(context):
    with pytest.raises(RuntimeError, match="run the real arm first"):
        run_results(context, [0, 1, 2], arm="merge_concat")
    run_results(context, [0, 1, 2], arm="real")
    run_results(context, [0, 1, 2], arm="merge_concat")
    run_results(context, [0, 1, 2], arm="merge_reencode")
    real = {row["qid"]: row for row in logged_rows(context, arm="real")}
    for row in logged_rows(context, arm="merge_concat"):
        assert row["predicted"] == real[row["qid"]]["predicted"]
        assert row["agents"][2]["gen_ids"] == real[row["qid"]]["agents"][2]["gen_ids"]
        assert row["agents"][:2] == real[row["qid"]]["agents"][:2]
    for row in logged_rows(context, arm="merge_reencode"):
        assert row["audit_logs"][0]["strategy"] == "reencode"
        assert row["hit_limit_agent2"] is not None
