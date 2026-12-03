"""Fan-in under protocol v2 (lakv/recursive_pipeline.py), on a tiny random-weight CPU model with fake template tokenizers.

One test per function. The last block runs every B5 arm and asserts directly which child is replaced, the total merged
length and the merge order.
"""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, TemplateTokenizer  # noqa: E402
from harness.arm_parity import force_stop_at_step, make_tiny_model  # noqa: E402
from harness.fanin_arms import fanin_arm  # noqa: E402
from harness.prompt_truth import check_prompt  # noqa: E402
from lakv.causal_audit import DiskKVAuditPool  # noqa: E402
from lakv.donor_traces import LengthMatchedSource, rebuild_cache  # noqa: E402
from lakv.protocol import ProtocolSwitches, relayed_turn_ids, resolve_switches  # noqa: E402
from lakv.recursive_pipeline import (  # noqa: E402
    ChildTurn,
    RecursiveKVPipeline,
    RecursivePipelineConfig,
    neutral_aggregator_prompt,
)

V2 = resolve_switches("v2", {"d4_wording": "b1"})
STOP_STEP = 6
BUDGET = 8


def passages(index, extra=0):
    """Ten passages. `extra` characters longer per passage make the children's caches a little longer."""
    return [f"[T{index}{i}] Alpha {index} text number {i} of the set." + "x" * extra for i in range(10)]


def question(index):
    return f"Where does Beta {index} live?"


def make_pipe(style="qwen", switches=V2, stop_step=STOP_STEP, budget=BUDGET, penalty=1.05, **config):
    model = make_tiny_model(VOCAB, STOP_IDS[style])
    if stop_step is not None:
        force_stop_at_step(model, STOP_IDS[style][0], stop_step)
    settings = dict(n_children=2, child_max_new_tokens=budget, aggregator_max_new_tokens=budget, switches=switches)
    settings.update(config)
    pipe_config = RecursivePipelineConfig(**settings)
    pipe_config.generation_kwargs = {"do_sample": False, "repetition_penalty": penalty}
    return RecursiveKVPipeline(model, TemplateTokenizer(style), pipe_config, device="cpu")


def prompt_ids(pipe, text="hello there, a prompt long enough"):
    return pipe._build_prompt_ids("system words", text)


def cache_length(kv):
    return int(kv[0][0].shape[2])


def reference_decode(model, ids, penalty, max_new, stop_ids):
    """Greedy decode with the penalty over this turn's generated tokens only (the first token is unpenalised)."""
    generated = []
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
        cache = out.past_key_values
        logits = out.logits[0, -1].clone()
        for _ in range(max_new):
            for token in set(generated):
                logits[token] = logits[token] * penalty if logits[token] < 0 else logits[token] / penalty
            token = int(logits.argmax())
            generated.append(token)
            if token in stop_ids:
                break
            out = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            logits = out.logits[0, -1].clone()
    return generated


# ── the aggregator prompt (D4) ──────────────────────────────────────────────


@pytest.mark.parametrize("wording, other", [("neutral", "b1"), ("b1", "neutral")])
def test_neutral_aggregator_prompt_neutral_and_b1_are_one_prompt(wording, other):
    assert neutral_aggregator_prompt(wording) == neutral_aggregator_prompt(other)


def test_neutral_aggregator_prompt_explicit_wording_differs_and_unknown_wording_raises():
    assert neutral_aggregator_prompt("b1_explicit") != neutral_aggregator_prompt("b1")
    with pytest.raises(ValueError, match="d4_wording"):
        neutral_aggregator_prompt("other")


@pytest.mark.parametrize("wording", ["neutral", "b1", "b1_explicit"])
def test_neutral_aggregator_prompt_is_true_in_every_arm(wording):
    arms = ["real", "none", "wrong", "zeroed", "random", "text_real"]
    report = check_prompt(neutral_aggregator_prompt(wording), arms)
    assert report["unknown"] == []
    assert report["false"] == []
    assert report["misleading"] == []


def test_aggregator_prompt_follows_the_d4_switch():
    assert make_pipe(switches=V2)._aggregator_system_prompt() == neutral_aggregator_prompt("b1")
    off = make_pipe(switches=ProtocolSwitches(fix_d3=True))
    assert off._aggregator_system_prompt() == off.config.aggregator_system_prompt


# ── decoding (D1) ───────────────────────────────────────────────────────────


def test_decode_primed_generates_what_a_reference_decode_generates():
    pipe = make_pipe()
    ids = prompt_ids(pipe)
    decoded = pipe._decode_primed(ids, None, BUDGET, False)
    expected = reference_decode(pipe.model, ids, 1.05, BUDGET, pipe._eos_ids)
    assert decoded.gen_ids == expected
    assert cache_length(pipe._to_tuple(decoded.cache)) == ids.shape[1] + len(expected) - 1


def test_decode_primed_continues_after_a_given_cache():
    pipe = make_pipe()
    first = pipe._decode_primed(prompt_ids(pipe, "first"), None, BUDGET, False)
    kv = pipe._to_tuple(first.cache)
    second_ids = prompt_ids(pipe, "second")
    decoded = pipe._decode_primed(second_ids, kv, BUDGET, False)
    assert cache_length(pipe._to_tuple(decoded.cache)) == cache_length(kv) + second_ids.shape[1] + len(decoded.gen_ids) - 1


def test_decode_primed_when_the_first_token_is_a_stop_token_generates_nothing():
    pipe = make_pipe(stop_step=0)
    ids = prompt_ids(pipe)
    decoded = pipe._decode_primed(ids, None, BUDGET, False)
    assert decoded.gen_ids == []
    assert cache_length(pipe._to_tuple(decoded.cache)) == ids.shape[1]


def test_decode_primed_with_a_budget_of_one_returns_only_the_first_token():
    pipe = make_pipe(stop_step=None)
    decoded = pipe._decode_primed(prompt_ids(pipe), None, 1, False)
    assert len(decoded.gen_ids) == 1


def test_decode_primed_keeps_the_logits_of_every_token_when_asked():
    pipe = make_pipe()
    decoded = pipe._decode_primed(prompt_ids(pipe), None, BUDGET, True)
    assert len(decoded.scores) == len(decoded.gen_ids)
    assert pipe._decode_primed(prompt_ids(pipe), None, BUDGET, False).scores == []


def test_decode_whole_prompt_returns_only_the_new_tokens_and_a_cache_without_the_last_one():
    pipe = make_pipe()
    ids = prompt_ids(pipe)
    decoded = pipe._decode_whole_prompt(ids, BUDGET, False)
    assert 0 < len(decoded.gen_ids) <= BUDGET
    assert cache_length(pipe._to_tuple(decoded.cache)) == ids.shape[1] + len(decoded.gen_ids) - 1


# ── the stop token (D3) ─────────────────────────────────────────────────────


def teacher_forced_kv(pipe, token_ids):
    return pipe._to_tuple(pipe.model(input_ids=torch.tensor([token_ids]), use_cache=True).past_key_values)


def assert_same_cache(first, second):
    assert cache_length(first) == cache_length(second)
    for (k1, v1), (k2, v2) in zip(first, second):
        assert torch.allclose(k1, k2, atol=1e-5) and torch.allclose(v1, v2, atol=1e-5)


def test_with_stop_tail_after_a_natural_stop_feeds_the_stop_token():
    pipe = make_pipe()
    ids = prompt_ids(pipe)
    decoded = pipe._decode_primed(ids, None, BUDGET, False)
    assert decoded.gen_ids[-1] in pipe._eos_ids
    kv, entry = pipe._with_stop_tail(pipe._to_tuple(decoded.cache), decoded.gen_ids)
    assert entry["capped"] is False and entry["appended_token_ids"] == [decoded.gen_ids[-1]]
    assert_same_cache(kv, teacher_forced_kv(pipe, ids[0].tolist() + decoded.gen_ids))


def test_with_stop_tail_after_a_capped_turn_feeds_the_last_token_and_a_stop_token():
    pipe = make_pipe(stop_step=None)
    ids = prompt_ids(pipe)
    decoded = pipe._decode_primed(ids, None, 3, False)
    stop = pipe.tokenizer.eos_token_id
    kv, entry = pipe._with_stop_tail(pipe._to_tuple(decoded.cache), decoded.gen_ids)
    assert entry["capped"] is True and entry["appended_token_ids"] == [decoded.gen_ids[-1], stop]
    assert_same_cache(kv, teacher_forced_kv(pipe, relayed_turn_ids(ids[0].tolist(), decoded.gen_ids, pipe._eos_ids, stop)))


def test_with_stop_tail_after_an_empty_turn_feeds_one_stop_token():
    pipe = make_pipe(stop_step=0)
    ids = prompt_ids(pipe)
    decoded = pipe._decode_primed(ids, None, BUDGET, False)
    kv, entry = pipe._with_stop_tail(pipe._to_tuple(decoded.cache), decoded.gen_ids)
    assert entry["appended_token_ids"] == [pipe.tokenizer.eos_token_id]
    assert cache_length(kv) == ids.shape[1] + 1


# ── a child's turn ──────────────────────────────────────────────────────────


def test_run_child_v2_relays_a_stream_that_ends_with_a_stop_token():
    pipe = make_pipe()
    turn = pipe._run_child_v2(question(0), passages(0)[:5])
    stop = pipe.tokenizer.eos_token_id
    stream = relayed_turn_ids(turn.prompt_ids, turn.gen_ids, pipe._eos_ids, stop)
    assert turn.d3["capped"] is False
    assert_same_cache(turn.kv, teacher_forced_kv(pipe, stream))
    assert turn.text == pipe.tokenizer.decode(turn.gen_ids, skip_special_tokens=True)


def test_run_child_v2_without_d3_leaves_the_last_sampled_token_out_of_the_cache():
    pipe = make_pipe(switches=ProtocolSwitches(fix_d1_hop0=True))
    turn = pipe._run_child_v2(question(0), passages(0)[:5])
    assert turn.d3 is None
    assert cache_length(turn.kv) == len(turn.prompt_ids) + len(turn.gen_ids) - 1


def test_run_child_v2_decode_follows_the_d1_hop0_switch():
    primed = make_pipe(switches=ProtocolSwitches(fix_d1_hop0=True), penalty=1.5)
    whole = make_pipe(switches=ProtocolSwitches(), penalty=1.5)
    group = passages(0)[:5]
    expected_ids = primed._build_prompt_ids(primed.config.child_system_prompt,
                                            "Passages:\n" + "\n\n".join(group) + f"\n\nQuestion: {question(0)}")
    assert primed._run_child_v2(question(0), group).gen_ids == reference_decode(
        primed.model, expected_ids, 1.5, BUDGET, primed._eos_ids)
    assert whole._run_child_v2(question(0), group).gen_ids == whole._decode_whole_prompt(expected_ids, BUDGET, False).gen_ids


def test_child_forward_calls_rebuild_the_childs_cache():
    pipe = make_pipe()
    turn = pipe._run_child_v2(question(0), passages(0)[:5])
    calls = pipe.child_forward_calls(turn)
    assert sum(len(call) for call in calls) == cache_length(turn.kv)
    assert_same_cache(rebuild_cache(pipe.model, calls, "cpu"), turn.kv)


def test_child_forward_calls_need_d3_and_the_d1_hop0_decode():
    pipe = make_pipe(switches=ProtocolSwitches(fix_d3=True))
    turn = ChildTurn(kv=(), text="", prompt_ids=[1, 2], gen_ids=[3])
    with pytest.raises(ValueError, match="fix_d3 and fix_d1_hop0"):
        pipe.child_forward_calls(turn)


# ── the aggregator's turn ───────────────────────────────────────────────────


def test_relayed_text_adds_the_stop_token_only_with_d7_and_d3():
    stop_text = TemplateTokenizer("qwen").decode([STOP_IDS["qwen"][0]])
    assert make_pipe()._relayed_text("findings") == "findings" + stop_text
    assert make_pipe(switches=ProtocolSwitches(fix_d3=True))._relayed_text("findings") == "findings"
    assert make_pipe(switches=ProtocolSwitches(fix_d7=True))._relayed_text("findings") == "findings"


def test_without_leading_bos_strips_the_bos_of_mistral_and_leaves_qwen_alone():
    mistral = make_pipe("mistral")
    ids = mistral._build_prompt_ids("system", "user text")
    assert ids[0, 0].item() == mistral.tokenizer.bos_token_id
    stripped = mistral._without_leading_bos(ids)
    assert stripped.shape[1] == ids.shape[1] - 1 and stripped[0, 0].item() != mistral.tokenizer.bos_token_id
    qwen = make_pipe("qwen")
    qwen_ids = qwen._build_prompt_ids("system", "user text")
    assert qwen._without_leading_bos(qwen_ids) is qwen_ids


def merged_for(pipe, index=0):
    turns = [pipe._run_child_v2(question(index), group) for group in (passages(index)[0::2], passages(index)[1::2])]
    return turns, pipe.merge_child_kv([turn.kv for turn in turns], rope_theta=pipe._get_rope_theta())


def test_aggregate_v2_drops_the_bos_after_a_cache_and_keeps_it_without_one():
    pipe = make_pipe("mistral")
    turns, merged = merged_for(pipe)
    bos = pipe.tokenizer.bos_token_id
    _decoded, with_cache = pipe._aggregate_v2(question(0), merged, [t.text for t in turns])
    _decoded, without_cache = pipe._aggregate_v2(question(0), None, [])
    assert with_cache[0, 0].item() != bos
    assert without_cache[0, 0].item() == bos
    assert with_cache.shape[1] == without_cache.shape[1] - 1


def test_aggregate_v2_continues_the_merged_cache_and_uses_the_neutral_prompt():
    pipe = make_pipe()
    turns, merged = merged_for(pipe)
    decoded, ids = pipe._aggregate_v2(question(0), merged, [t.text for t in turns])
    assert cache_length(pipe._to_tuple(decoded.cache)) == cache_length(merged) + ids.shape[1] + len(decoded.gen_ids) - 1
    assert neutral_aggregator_prompt("b1") in pipe.tokenizer.decode(ids[0].tolist())


def test_aggregate_v2_text_channel_writes_each_childs_text_and_stop_token_into_the_prompt():
    pipe = make_pipe(return_channel="text")
    stop_text = pipe.tokenizer.decode([pipe.tokenizer.eos_token_id])
    _decoded, ids = pipe._aggregate_v2(question(0), None, ["first finding", "second finding"])
    text = pipe.tokenizer.decode(ids[0].tolist())
    assert f"Sub-agent 0: first finding{stop_text}" in text and f"Sub-agent 1: second finding{stop_text}" in text


def test_aggregate_v2_decode_scope_follows_the_switches_when_no_cache_is_relayed():
    group = make_pipe(switches=ProtocolSwitches(fix_d1_receivers=True), penalty=1.5)
    plain = make_pipe(switches=ProtocolSwitches(fix_d4=True), penalty=1.5)
    ids = group._build_prompt_ids(group._aggregator_system_prompt(), "Question: " + question(0))
    primed, _ = group._aggregate_v2(question(0), None, [])
    whole, _ = plain._aggregate_v2(question(0), None, [])
    assert primed.gen_ids == reference_decode(group.model, ids, 1.5, BUDGET, group._eos_ids)
    plain_ids = plain._build_prompt_ids(plain._aggregator_system_prompt(), "Question: " + question(0))
    assert whole.gen_ids == plain._decode_whole_prompt(plain_ids, BUDGET, False).gen_ids


def test_agent_record_keeps_the_exact_prompt_and_what_the_agent_generated():
    pipe = make_pipe()
    ids = prompt_ids(pipe)
    record = pipe._agent_record(2, "aggregator", ids[0].tolist(), [5, 6], "out", 17, 8)
    assert record == {"agent": 2, "role": "aggregator", "prompt": pipe.tokenizer.decode(ids[0].tolist()),
                      "prompt_ids": ids[0].tolist(), "gen_ids": [5, 6], "output": "out", "relayed_cache_len": 17,
                      "max_new_tokens": 8}


def test_merged_kv_equals_merge_child_kv_and_moves_only_keys_for_a_shift_control():
    pipe = make_pipe()
    turns, merged = merged_for(pipe)
    kvs = [turn.kv for turn in turns]
    assert_same_cache(pipe._merged_kv(kvs, 2, {}), merged)
    shifted = pipe._merged_kv(kvs, 2, {0: 3, 1: -2})
    assert cache_length(shifted) == cache_length(merged)
    assert all(torch.equal(v1, v2) for (_k1, v1), (_k2, v2) in zip(shifted, merged))
    assert not torch.equal(shifted[0][0], merged[0][0])


def test_config_refuses_protocol_switches_with_the_synthesis_channel():
    with pytest.raises(ValueError, match="kv_synthesis"):
        RecursivePipelineConfig(return_channel="kv_synthesis", switches=V2)
    RecursivePipelineConfig(return_channel="kv_synthesis")   # v1: allowed


def test_uses_protocol_v2_is_off_with_every_switch_off_and_no_agent_records_are_kept():
    pipe = make_pipe(switches=ProtocolSwitches())
    assert pipe._uses_protocol_v2() is False and make_pipe()._uses_protocol_v2() is True
    result = pipe.run(question(0), passages(0))
    assert result.agents == []


# ── every B5 arm: which child is replaced, the total length, the merge order ─


class Capture:
    """Records the caches that run() merges, in merge order, and the merged cache the aggregator continues from."""

    def __init__(self, pipe):
        self.inputs = None
        self.merged = None
        original = pipe._merged_kv

        def recording(merge_order_kvs, n_children, gap_deltas):
            self.inputs = list(merge_order_kvs)
            self.merged = original(merge_order_kvs, n_children, gap_deltas)
            return self.merged

        pipe._merged_kv = recording


@pytest.fixture(scope="module")
def donor_pool(tmp_path_factory):
    """Donor children of four held-out questions, one pool per child index. Each donor is a little longer than the
    scored question's child (about 2.5%, inside the 5% window), so a substitution moves the later positions."""
    pool = DiskKVAuditPool(tmp_path_factory.mktemp("fanin_pool"))
    pipe = make_pipe(record_audit_pool=pool)
    for index in range(1, 5):
        pipe.run(question(index), passages(index, extra=5))
    pool.mark_complete()
    return pool


def run_arm(arm_name, relay="kv", donor_pool=None, **config):
    arm = fanin_arm(arm_name, "cache" if relay == "kv" else "text")
    source = LengthMatchedSource(donor_pool) if arm.needs_donor_pool else None
    pipe = make_pipe(return_channel=arm.return_channel, causal_audit_mode=arm.audit_mode,
                     causal_audit_child_idx=arm.child_idx, reverse_child_merge_order=arm.reverse_merge,
                     donor_source=source, **config)
    capture = Capture(pipe)
    result = pipe.run(question(0), passages(0))
    return pipe, capture, result


@pytest.fixture(scope="module")
def real_run():
    _pipe, capture, result = run_arm("real")
    return capture, result


def same_kv(first, second):
    """Two caches (tuples of per-layer (key, value)) are bit-for-bit equal."""
    return all(torch.equal(k1, k2) and torch.equal(v1, v2) for (k1, v1), (k2, v2) in zip(first, second))


def same_children(first, second):
    """Two lists of child caches are equal child by child."""
    return len(first) == len(second) and all(same_kv(a, b) for a, b in zip(first, second))


def test_arm_real_merges_both_real_children_in_order(real_run):
    capture, result = real_run
    assert len(capture.inputs) == 2
    assert cache_length(capture.merged) == sum(cache_length(kv) for kv in capture.inputs)
    assert [agent["role"] for agent in result.agents] == ["child", "child", "aggregator"]
    assert result.agents[2]["relayed_cache_len"] == cache_length(capture.merged)
    assert result.audit_logs == []


def test_arm_reverse_merge_puts_child_one_first_with_real_content(real_run):
    real, _result = real_run
    _pipe, capture, result = run_arm("reverse_merge")
    assert same_kv(capture.inputs[0], real.inputs[1]) and same_kv(capture.inputs[1], real.inputs[0])
    assert cache_length(capture.merged) == cache_length(real.merged)
    assert not same_kv(capture.merged, real.merged)   # another order, another merged cache
    assert result.audit_logs == []


def test_arm_none_relays_no_cache():
    _pipe, capture, result = run_arm("none")
    assert capture.merged is None
    assert result.agents[2]["relayed_cache_len"] == 0 and len(result.agents) == 3
    assert [log["agent_idx"] for log in result.audit_logs] == [0, 1]
    assert {log["mode"] for log in result.audit_logs} == {"dropped"}


@pytest.mark.parametrize("replaced, kept", [(0, 1), (1, 0)])
def test_arm_one_child_none_drops_exactly_that_child(real_run, replaced, kept):
    real, _result = real_run
    _pipe, capture, result = run_arm(f"one_child_none_c{replaced}")
    assert len(capture.inputs) == 1
    assert same_children(capture.inputs, [real.inputs[kept]])
    assert cache_length(capture.merged) == cache_length(real.inputs[kept])
    assert [log["agent_idx"] for log in result.audit_logs] == [replaced % 2]


@pytest.mark.parametrize("replaced, kept", [(0, 1), (1, 0)])
def test_arm_one_child_wrong_replaces_exactly_that_child_by_a_donor_within_five_percent(
        real_run, donor_pool, replaced, kept):
    real, _result = real_run
    _pipe, capture, result = run_arm(f"one_child_wrong_c{replaced}", donor_pool=donor_pool)
    index = replaced % 2
    assert same_kv(capture.inputs[kept], real.inputs[kept])
    assert not same_kv(capture.inputs[index], real.inputs[index])
    log = result.audit_logs[0]
    assert len(result.audit_logs) == 1 and log["agent_idx"] == index and log["mode"] == "length_matched"
    assert abs(log["donor_cache_len"] - log["target_cache_len"]) <= 0.05 * log["target_cache_len"]
    assert cache_length(capture.inputs[index]) == log["donor_cache_len"]
    assert cache_length(capture.merged) == cache_length(real.inputs[kept]) + log["donor_cache_len"]


def test_arm_wrong_replaces_every_child_by_a_donor(real_run, donor_pool):
    real, _result = real_run
    _pipe, capture, result = run_arm("wrong", donor_pool=donor_pool)
    assert [log["agent_idx"] for log in result.audit_logs] == [0, 1]
    for index, log in enumerate(result.audit_logs):
        assert log["donor_question_key"] and not same_kv(capture.inputs[index], real.inputs[index])
        assert abs(log["donor_cache_len"] - cache_length(real.inputs[index])) <= 0.05 * cache_length(real.inputs[index])
    assert cache_length(capture.merged) == sum(log["donor_cache_len"] for log in result.audit_logs)


def test_arm_zeroed_and_random_keep_every_childs_length_and_change_its_content(real_run):
    real, _result = real_run
    _pipe, zeroed, _log = run_arm("zeroed")
    _pipe, random, _log = run_arm("random")
    for substituted in (zeroed, random):
        assert [cache_length(kv) for kv in substituted.inputs] == [cache_length(kv) for kv in real.inputs]
        assert cache_length(substituted.merged) == cache_length(real.merged)
        assert not same_children(substituted.inputs, real.inputs)
    assert all(torch.count_nonzero(k) == 0 and torch.count_nonzero(v) == 0 for kv in zeroed.inputs for k, v in kv)
    assert all(torch.count_nonzero(k) > 0 for kv in random.inputs for k, _v in kv)


def test_arm_random_noise_is_seeded_per_question_by_d11(real_run):
    _pipe, first, _log = run_arm("random")
    _pipe, second, _log = run_arm("random")
    assert same_children(first.inputs, second.inputs)
    _pipe, unseeded, _log = run_arm("random", switches=ProtocolSwitches(fix_d3=True, fix_d1_hop0=True))
    assert not same_children(first.inputs, unseeded.inputs)


def test_arm_shift_control_keeps_the_real_content_and_moves_only_the_keys(real_run, donor_pool):
    real, _result = real_run
    _pipe, capture, result = run_arm("shift_control", donor_pool=donor_pool)
    assert same_children(capture.inputs, real.inputs)        # content intact, same lengths, same order
    assert cache_length(capture.merged) == cache_length(real.merged)
    assert [log["mode"] for log in result.audit_logs] == ["shift_control", "shift_control"]
    assert all(torch.equal(v1, v2) for (_k1, v1), (_k2, v2) in zip(capture.merged, real.merged))
    deltas = [log["delta_positions"] for log in result.audit_logs]
    assert all(delta > 0 for delta in deltas)                  # the donors are longer, so the geometry moved
    assert not torch.equal(capture.merged[0][0], real.merged[0][0])   # ... and so did the keys


def test_arm_real_as_text_relays_the_childrens_text_and_no_cache():
    _pipe, capture, result = run_arm("real", relay="text")
    assert capture.merged is None and result.agents[2]["relayed_cache_len"] == 0
    stop_text = TemplateTokenizer("qwen").decode([STOP_IDS["qwen"][0]])
    for index, text in enumerate(result.child_texts):
        assert f"Sub-agent {index}: {text}{stop_text}" in result.agents[2]["prompt"]


# ── fanin_text_ids: the merged cache's stream as input ids ──────────────────


def saved_children(turns):
    """What the real arm's log keeps of each child (_agent_record): the exact prompt ids and generated ids."""
    return [{"agent": i, "role": "child", "prompt_ids": turn.prompt_ids, "gen_ids": turn.gen_ids, "output": turn.text,
             "max_new_tokens": BUDGET, "relayed_cache_len": 0} for i, turn in enumerate(turns)]


@pytest.mark.parametrize("style", ["qwen", "mistral"])
def test_stream_ids_are_child_0_then_child_1_then_the_aggregator_prompt(style):
    pipe = make_pipe(style)
    turns, merged = merged_for(pipe)
    whole, prompt = pipe.stream_ids(question(0), saved_children(turns))
    _decoded, cache_arm_prompt = pipe._aggregate_v2(question(0), merged, [t.text for t in turns])
    expected = []
    for turn in turns:
        expected += relayed_turn_ids(turn.prompt_ids, turn.gen_ids, pipe._eos_ids, pipe.tokenizer.eos_token_id)
    assert whole[0].tolist() == expected + cache_arm_prompt[0].tolist()
    assert prompt[0].tolist() == cache_arm_prompt[0].tolist()
    # the child part is exactly as long as the merged cache it stands for
    assert whole.shape[1] - prompt.shape[1] == cache_length(merged)


def test_run_from_stream_decodes_after_the_stream_with_no_cache_and_logs_it():
    pipe = make_pipe()
    turns, _merged = merged_for(pipe)
    children = saved_children(turns)
    whole, _prompt = pipe.stream_ids(question(0), children)
    result = pipe.run_from_stream(question(0), children)
    assert result.agents[:2] == children
    aggregator = result.agents[2]
    assert aggregator["role"] == "aggregator" and aggregator["relayed_cache_len"] == 0
    assert aggregator["prompt_ids"] == whole[0].tolist()
    assert aggregator["gen_ids"] == pipe._decode_primed(whole, None, BUDGET, False).gen_ids


def test_stream_ids_refuse_a_pipeline_without_the_stop_token_fix():
    pipe = make_pipe(switches=ProtocolSwitches(fix_d4=True))
    with pytest.raises(ValueError, match="fix_d3"):
        pipe.stream_ids(question(0), [])
