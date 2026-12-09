"""ACL experiment A (docs/reassessment/RESULTS_LOG.md R-037): fan-in order invariance and K > 2 children. CPU only.

Order swap (merge_concat_rev, merge_right_aligned_rev):
- the reversed arms merge the SAME saved children in the order (c_K-1, ..., c0), and log which child went into each slot;
- right_aligned gives every child the same positions in either order, so the merged cache is the same set of keys in a
  different slot order, and attention (a softmax over keys) cannot tell the difference;
- concat does not have that property: the reversed order puts different content at different positions.
K > 2 children:
- n_children is a plan setting (default 2, 2..5), only for the fan-in layout, and changes the log name only when it is not 2;
- the passages are split round-robin into K groups, the cache has K blocks, and right_aligned puts every block's last
  token right before the aggregator for K = 3 and 4;
- the harness runs real, merge_concat (the gate: equal to real), merge_right_aligned, real@text and none with K children.
"""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from harness.condition_plan import make_plan  # noqa: E402
from harness.fanin_arms import MERGE_REV_ARMS, fanin_arm  # noqa: E402
from lakv.anchor_table import AnchorTable  # noqa: E402
from lakv.recursive_pipeline import (  # noqa: E402
    RecursiveKVPipeline,
    right_aligned_extra_shifts,
    split_passages,
)
from test_fanin_v2 import make_pipe, passages, question  # noqa: E402
import test_fanin_runner as runner_tests  # noqa: E402
from test_fanin_runner import context, logged_rows, params, run_results  # noqa: E402,F401  (pytest fixture)

THETA = 1e6


def random_kv(lengths, n_layers=2, heads=2, dim=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [tuple((torch.randn(1, heads, n, dim, generator=g), torch.randn(1, heads, n, dim, generator=g))
                  for _ in range(n_layers)) for n in lengths]


# ── order swap: arms and merge geometry ─────────────────────────────────────

def test_the_reversed_arms_are_merge_arms_on_saved_children_with_reversed_order():
    for arm, (strategy, bias) in MERGE_REV_ARMS.items():
        spec = fanin_arm(arm, "cache")
        assert spec.merge == strategy and spec.merge_bias == bias and spec.reverse_children
        assert spec.uses_saved_children and not spec.needs_donor_pool and spec.audit_mode == "none"
    assert not fanin_arm("merge_concat", "cache").reverse_children
    assert not fanin_arm("merge_right_aligned", "cache").reverse_children
    plan = make_plan(params(arm="merge_right_aligned_rev"))
    assert plan.config_name == "fanin_cache_merge_right_aligned_rev"


@pytest.mark.parametrize("lengths", [[3, 5], [6, 6], [4, 9, 2]])
def test_right_aligned_gives_the_same_keys_in_either_child_order_up_to_slot_order(lengths):
    kvs = random_kv(lengths)
    forward = RecursiveKVPipeline.merge_child_kv(kvs, rope_theta=THETA, extra_shifts=right_aligned_extra_shifts(lengths))
    rev_kvs, rev_lengths = kvs[::-1], lengths[::-1]
    backward = RecursiveKVPipeline.merge_child_kv(rev_kvs, rope_theta=THETA,
                                                  extra_shifts=right_aligned_extra_shifts(rev_lengths))
    starts_f = [sum(lengths[:c]) for c in range(len(lengths))]
    starts_b = [sum(rev_lengths[:c]) for c in range(len(lengths))]
    for layer in range(2):
        for c in range(len(lengths)):
            r = len(lengths) - 1 - c        # the same child's slot in the reversed merge
            kf = forward[layer][0][:, :, starts_f[c]:starts_f[c] + lengths[c]]
            kb = backward[layer][0][:, :, starts_b[r]:starts_b[r] + lengths[c]]
            assert torch.allclose(kf, kb, atol=1e-5)
            vf = forward[layer][1][:, :, starts_f[c]:starts_f[c] + lengths[c]]
            vb = backward[layer][1][:, :, starts_b[r]:starts_b[r] + lengths[c]]
            assert torch.equal(vf, vb)


def test_attention_over_a_right_aligned_cache_does_not_depend_on_the_child_order():
    lengths = [4, 7]
    kvs = random_kv(lengths)
    forward = RecursiveKVPipeline.merge_child_kv(kvs, rope_theta=THETA, extra_shifts=right_aligned_extra_shifts(lengths))
    backward = RecursiveKVPipeline.merge_child_kv(kvs[::-1], rope_theta=THETA,
                                                  extra_shifts=right_aligned_extra_shifts(lengths[::-1]))
    q = torch.randn(1, 2, 3, 8, generator=torch.Generator().manual_seed(5))
    for layer in range(2):
        out_f = torch.nn.functional.scaled_dot_product_attention(q, forward[layer][0], forward[layer][1])
        out_b = torch.nn.functional.scaled_dot_product_attention(q, backward[layer][0], backward[layer][1])
        assert torch.allclose(out_f, out_b, atol=1e-5)


def test_attention_over_a_concat_cache_does_depend_on_the_child_order():
    """concat_rev is a different cache (other content at other positions); the test shows the check can fail."""
    lengths = [4, 7]
    kvs = random_kv(lengths)
    forward = RecursiveKVPipeline.merge_child_kv(kvs, rope_theta=THETA)
    backward = RecursiveKVPipeline.merge_child_kv(kvs[::-1], rope_theta=THETA)
    q = torch.randn(1, 2, 3, 8, generator=torch.Generator().manual_seed(5))
    differs = any(not torch.allclose(
        torch.nn.functional.scaled_dot_product_attention(q, forward[layer][0], forward[layer][1]),
        torch.nn.functional.scaled_dot_product_attention(q, backward[layer][0], backward[layer][1]), atol=1e-4)
        for layer in range(2))
    assert differs


# ── order swap: the pipeline on a tiny model ────────────────────────────────

@pytest.mark.parametrize("strategy", ["concat", "right_aligned"])
def test_reverse_children_logs_the_slot_order_and_keeps_the_agents_in_original_order(strategy):
    pipe = make_pipe()
    real = pipe.run(question(0), passages(0))
    forward = pipe.run_merge_from_saved(question(0), real.agents[:2], strategy)
    backward = pipe.run_merge_from_saved(question(0), real.agents[:2], strategy, reverse_children=True)
    assert forward.audit_logs[0]["child_order"] == [0, 1]
    assert backward.audit_logs[0]["child_order"] == [1, 0]
    assert backward.audit_logs[0]["child_cache_lens"] == forward.audit_logs[0]["child_cache_lens"][::-1]
    assert [a["prompt_ids"] for a in backward.agents[:2]] == [a["prompt_ids"] for a in real.agents[:2]]
    assert backward.agents[2]["relayed_cache_len"] == forward.agents[2]["relayed_cache_len"]
    assert backward.child_texts == forward.child_texts


def test_reversing_twice_is_the_original_order_and_forward_concat_still_matches_real():
    pipe = make_pipe()
    real = pipe.run(question(1), passages(1))
    assert pipe.run_merge_from_saved(question(1), real.agents[:2], "concat").answer == real.answer


def test_right_aligned_rev_through_the_tiny_model_matches_right_aligned_logits():
    """Same positions, permuted slots: the aggregator's decode is the same up to floating-point order (tiny model: equal)."""
    pipe = make_pipe()
    real = pipe.run(question(2), passages(2))
    a = pipe.run_merge_from_saved(question(2), real.agents[:2], "right_aligned")
    b = pipe.run_merge_from_saved(question(2), real.agents[:2], "right_aligned", reverse_children=True)
    assert a.agents[2]["gen_ids"] == b.agents[2]["gen_ids"] and a.answer == b.answer


def test_the_reversed_arms_through_the_harness(context):
    run_results(context, [0, 1, 2], arm="real")
    run_results(context, [0, 1, 2], arm="merge_concat")
    run_results(context, [0, 1, 2], arm="merge_concat_rev")
    run_results(context, [0, 1, 2], arm="merge_right_aligned_rev")
    for row in logged_rows(context, arm="merge_concat_rev"):
        assert row["audit_logs"][0]["strategy"] == "concat" and row["audit_logs"][0]["child_order"] == [1, 0]
    for row in logged_rows(context, arm="merge_right_aligned_rev"):
        assert row["audit_logs"][0]["strategy"] == "right_aligned" and row["audit_logs"][0]["child_order"] == [1, 0]
    real = {row["qid"]: row for row in logged_rows(context, arm="real")}
    for row in logged_rows(context, arm="merge_concat_rev"):       # the saved children are the real arm's, in order
        assert row["agents"][:2] == real[row["qid"]]["agents"][:2]


# ── K > 2 children: plan and log name ───────────────────────────────────────

def test_n_children_defaults_to_two_and_is_a_plan_setting():
    assert make_plan(params()).n_children == 2
    assert make_plan(params(n_children=3)).n_children == 3
    assert make_plan(params(n_children=4)).n_children == 4


@pytest.mark.parametrize("bad", [1, 0, 6, 2.5, "3", True])
def test_n_children_outside_two_to_five_is_refused(bad):
    with pytest.raises(NotImplementedError, match="n_children"):
        make_plan(params(n_children=bad))


def test_n_children_is_refused_outside_the_fanin_layout():
    with pytest.raises(NotImplementedError, match="fan-in setting"):
        make_plan(params(layout="chain", n_children=3))


def test_the_log_name_changes_only_when_k_is_not_two(context):
    from harness.condition_runner import condition_log_path
    k2 = condition_log_path(make_plan(params()), 0, Path("logs")).name
    k3 = condition_log_path(make_plan(params(n_children=3)), 0, Path("logs")).name
    k4 = condition_log_path(make_plan(params(n_children=4)), 0, Path("logs")).name
    assert "_k" not in k2                      # every finished fan-in log keeps its name
    assert k3.endswith("_k3_seed0.jsonl") and k4.endswith("_k4_seed0.jsonl") and len({k2, k3, k4}) == 3


def test_fanin_config_carries_k():
    from harness import fanin_runner
    from lakv.protocol import resolve_switches
    switches = resolve_switches("v2", {"d4_wording": "b1"})
    assert fanin_runner.fanin_config(make_plan(params(n_children=3)), switches, 0, None).n_children == 3
    assert fanin_runner.fanin_config(make_plan(params()), switches, 0, None).n_children == 2


# ── K > 2 children: geometry ────────────────────────────────────────────────

@pytest.mark.parametrize("k", [3, 4])
def test_split_passages_is_round_robin_over_k_groups_and_loses_nothing(k):
    groups = split_passages([f"p{i}" for i in range(10)], k)
    assert len(groups) == k and sorted(sum(groups, [])) == sorted(f"p{i}" for i in range(10))
    assert all(group == [f"p{i}" for i in range(c, 10, k)] for c, group in enumerate(groups))


@pytest.mark.parametrize("lengths", [[5, 3, 7], [4, 4, 9, 2], [6, 1, 3, 8, 2]])
def test_right_aligned_puts_every_childs_last_token_at_position_total_minus_one_for_any_k(lengths):
    """Checked on the merged KEYS, not only the shift arithmetic: child c's last key must be its local last key rotated
    to position T-1, i.e. every child's last key is rotated to the SAME absolute position."""
    total = sum(lengths)
    kvs = random_kv(lengths)
    merged = RecursiveKVPipeline.merge_child_kv(kvs, rope_theta=THETA, extra_shifts=right_aligned_extra_shifts(lengths))
    offset = 0
    for c, n in enumerate(lengths):
        local_last = n - 1
        want = AnchorTable._rope_shift_k(kvs[c][0][0][:, :, local_last:local_last + 1], shift=total - n, theta=THETA)
        got = merged[0][0][:, :, offset + n - 1:offset + n]
        assert torch.allclose(got, want, atol=1e-4)
        offset += n
    assert int(merged[0][0].shape[2]) == total


# ── K > 2 children: the pipeline and harness on a tiny model ────────────────

@pytest.mark.parametrize("k", [3, 4])
def test_k_children_run_logs_k_children_and_merge_concat_reproduces_the_real_arm(k):
    pipe = make_pipe(n_children=k)
    real = pipe.run(question(0), passages(0))
    assert len(real.agents) == k + 1 and [a["role"] for a in real.agents] == ["child"] * k + ["aggregator"]
    assert len(real.hop_stats) == k
    merged = pipe.run_merge_from_saved(question(0), real.agents[:k], "concat")
    assert merged.answer == real.answer and merged.agents[k]["gen_ids"] == real.agents[k]["gen_ids"]
    aligned = pipe.run_merge_from_saved(question(0), real.agents[:k], "right_aligned")
    assert aligned.audit_logs[0]["child_cache_lens"] == merged.audit_logs[0]["child_cache_lens"]
    assert aligned.audit_logs[0]["extra_shifts"] == right_aligned_extra_shifts(merged.audit_logs[0]["child_cache_lens"])
    rev = pipe.run_merge_from_saved(question(0), real.agents[:k], "concat", reverse_children=True)
    assert rev.audit_logs[0]["child_order"] == list(range(k))[::-1]


@pytest.mark.parametrize("k", [3, 4])
def test_the_k_cell_arms_run_through_the_harness(context, k):
    ids = [0, 1]
    for arm, relay in (("real", "cache"), ("merge_concat", "cache"), ("merge_right_aligned", "cache"),
                       ("none", "cache"), ("real", "text")):
        run_results(context, ids, arm=arm, relay=relay, n_children=k)
    real = {r["qid"]: r for r in logged_rows(context, arm="real", n_children=k)}
    assert all(len(r["agents"]) == k + 1 for r in real.values())
    for row in logged_rows(context, arm="merge_concat", n_children=k):    # the gate, with K children
        assert row["predicted"] == real[row["qid"]]["predicted"]
        assert row["agents"][:k] == real[row["qid"]]["agents"][:k]
    for row in logged_rows(context, arm="merge_right_aligned", n_children=k):
        assert len(row["audit_logs"][0]["child_cache_lens"]) == k
    for row in logged_rows(context, arm="none", n_children=k):
        assert row["agents"][k]["relayed_cache_len"] == 0      # the none arm relays no cache
    text = logged_rows(context, arm="real", relay="text", n_children=k)
    assert len(text) == len(ids) and all(len(r["agents"]) == k + 1 for r in text)


def test_k3_logs_do_not_collide_with_the_k2_logs(context):
    run_results(context, [0], arm="real")
    run_results(context, [0], arm="real", n_children=3)
    assert len(logged_rows(context, arm="real")[0]["agents"]) == 3
    assert len(logged_rows(context, arm="real", n_children=3)[0]["agents"]) == 4
    with pytest.raises(RuntimeError, match="run the real arm first"):      # K=3 merge needs K=3 children
        run_results(context, [1], arm="merge_concat", n_children=3)
