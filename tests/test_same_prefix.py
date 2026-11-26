"""CPU tests for harness/same_prefix.py."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.same_prefix import (  # noqa: E402
    ArgmaxStepSpy,
    argmax_ids,
    build_report,
    expected_divergence,
    format_report,
    last_row_full_forward,
    prefix_parts,
    receiver_stream_checks,
    report_from_logits,
    report_from_step,
    reports_differ,
    rule8_verdict,
    run_text_arm,
    streams_comparison,
)


def decode(ids):
    return "".join(f"t{i}" for i in ids)


# ── the spy ─────────────────────────────────────────────────────────────────

class FakeModel:
    def __init__(self, rows):
        self.rows = rows
        self.calls = 0

    def forward(self, input_ids=None, **kwargs):
        logits = torch.tensor(self.rows[self.calls]).reshape(1, 1, -1)
        self.calls += 1
        return SimpleNamespace(logits=logits)


def test_spy_records_argmax_top_k_and_ties():
    model = FakeModel([[0.0, 3.0, 1.0, 0.5, 0.2, 0.1], [2.0, 2.0, 0.0, 0.0, 0.0, 0.0], [9.0] + [0.0] * 5])
    spy = ArgmaxStepSpy(model, top_k=3)
    spy.install()
    spy.start("cache_hop1")
    model.forward(input_ids=None)
    model.forward(input_ids=None)
    spy.stop()
    model.forward(input_ids=None)
    steps = spy.steps["cache_hop1"]
    assert len(steps) == 2
    assert steps[0]["argmax_id"] == 1 and steps[0]["top_ids"][:2] == [1, 2] and not steps[0]["exact_tie"]
    assert steps[1]["argmax_id"] == 0          # exact tie: lowest index, like greedy decoding
    assert steps[1]["exact_tie"] is True
    assert argmax_ids(steps) == [1, 0]
    spy.uninstall()
    assert model.forward == spy.original_forward


# ── reports and rule 8 ──────────────────────────────────────────────────────

def _report(top1, gap, tie=False):
    return build_report([top1, 99], [10.0, 10.0 - gap], top1, decode) | {"exact_tie": tie}


def test_build_report_and_format():
    report = build_report([5, 6, 7], [10.0, 9.5, 3.0], 5, decode)
    assert report["gap"] == pytest.approx(0.5)
    assert report["top"][0] == {"id": 5, "token": "t5", "logit": 10.0}
    line = format_report("(a) text", report)
    assert line.startswith("  (a) text: gap 0.500 | 't5' 10.000, 't6' 9.500")
    assert format_report("(c)", None) == "  (c): not available"
    tied = build_report([1, 2], [4.0, 4.0], 1, decode)
    assert "EXACT TIE" in format_report("x", tied)


def test_report_from_step_and_logits():
    step = {"argmax_id": 3, "top_ids": [3, 4], "top_values": [2.0, 1.0], "exact_tie": False}
    assert report_from_step(step, decode)["gap"] == pytest.approx(1.0)
    assert report_from_step(None, decode) is None
    row = torch.tensor([0.0, 5.0, 4.0, 1.0, 0.0, 0.0])
    report = report_from_logits(row, decode, k=3)
    assert report["argmax_id"] == 1 and report["gap"] == pytest.approx(1.0)


def test_reports_differ():
    same = reports_differ(_report(1, 0.5), _report(1, 1.9))
    assert same["differs"] is False and same["top1_differs"] is False
    assert reports_differ(_report(1, 0.5), _report(1, 2.6))["differs"] is True       # gap differs by > 2
    assert reports_differ(_report(1, 0.5), _report(2, 0.5))["top1_differs"] is True  # argmax differs
    assert reports_differ(None, _report(1, 0.5))["comparable"] is False


def test_rule8_verdicts():
    base = _report(1, 0.5)
    assert rule8_verdict(base, _report(1, 0.6), _report(1, 0.7))["verdict"] == "neither_clause_met"
    assert rule8_verdict(base, _report(2, 0.5), _report(1, 0.5))["verdict"] == "decode_vs_prefill"
    assert rule8_verdict(base, _report(1, 3.0), _report(1, 0.5))["verdict"] == "decode_vs_prefill"
    assert rule8_verdict(base, _report(1, 0.6), _report(1, 4.0))["verdict"] == "relay_changes_distribution"
    assert rule8_verdict(base, _report(1, 0.6), _report(3, 0.6))["verdict"] == "relay_changes_distribution"
    assert rule8_verdict(base, None, _report(1, 0.5))["verdict"] == "not_comparable"
    assert rule8_verdict(base, _report(1, 0.6), None)["verdict"] == "not_comparable"


def test_rule8_exact_threshold_is_not_exceeded():
    # a gap difference of exactly 2.0 is not "more than 2 logits"
    assert rule8_verdict(_report(1, 0.5), _report(1, 2.5), _report(1, 0.5))["verdict"] == "neither_clause_met"


# ── token identity ──────────────────────────────────────────────────────────

def test_streams_comparison():
    ok = streams_comparison([1, 2, 3], [1, 2, 3], injected_len=3)
    assert ok["identical"] and ok["cache_len_matches_stream"] and ok["first_mismatch"] is None
    bad = streams_comparison([1, 2, 3], [1, 9, 3], injected_len=4)
    assert not bad["identical"] and bad["first_mismatch"] == 1 and not bad["cache_len_matches_stream"]


def test_receiver_stream_checks_flags_upstream_difference():
    cache_hops = [{"prompt_ids": [1, 2], "gen_ids": [3, 4, 5], "n_gen_in_cache": 2},
                  {"prompt_ids": [6], "gen_ids": [7, 8], "n_gen_in_cache": 1, "injected_len": 4},
                  {"prompt_ids": [9], "gen_ids": [10], "n_gen_in_cache": 0, "injected_len": 4 + 1 + 1}]
    text_hops = [dict(h) for h in cache_hops]
    text_hops[1] = {"prompt_ids": [6], "gen_ids": [99, 8], "n_gen_in_cache": 1}   # differs in a relayed token
    cache_ids = [[3, 4, 5], [7, 8], [10]]
    text_ids = [[3, 4, 5], [99, 8], [10]]
    checks = receiver_stream_checks(cache_hops, text_hops, cache_ids, text_ids)
    assert [c["hop"] for c in checks] == [1, 2]
    assert checks[0]["identical"] and checks[0]["upstream_identical"] and checks[0]["cache_len_matches_stream"]
    assert not checks[1]["identical"] and checks[1]["upstream_identical"] is False


# ── the text arm and the prefix ─────────────────────────────────────────────

def test_prefix_parts():
    hops = [{"prompt_ids": [1, 2], "gen_ids": [3, 4, 5], "n_gen_in_cache": 2},
            {"prompt_ids": [6], "gen_ids": [7, 8, 9], "n_gen_in_cache": 2}]
    parts = prefix_parts(hops, hop=1, index=2)
    assert parts == {"stream": [1, 2, 3, 4], "prompt": [6], "generated": [7, 8]}
    assert prefix_parts(hops, hop=1, index=0)["generated"] == []


class GenModel:
    """generate() appends two fixed tokens, never stops; records its inputs."""

    def __init__(self):
        self.inputs = []

    def generate(self, input_ids, max_new_tokens, **kwargs):
        self.inputs.append(input_ids[0].tolist())
        return torch.cat([input_ids, torch.tensor([[7, 8]])], dim=1)


def test_run_text_arm_builds_streams_from_ids():
    events = []
    spy = SimpleNamespace(start=lambda label: events.append(("start", label)), stop=lambda: events.append(("stop",)))
    model = GenModel()
    pipe = SimpleNamespace(
        config=SimpleNamespace(n_agents=3, final_max_new_tokens=5, intermediate_max_new_tokens=5, generation_kwargs={}),
        device="cpu", model=model, _agent_input_ids=lambda q, k: torch.tensor([[100 + k]]))
    hops = run_text_arm(pipe, spy, "q")
    assert [h["gen_ids"] for h in hops] == [[7, 8], [7, 8], [7, 8]]
    assert [h["n_gen_in_cache"] for h in hops] == [1, 1, 1]
    assert model.inputs[1] == [100, 7, 101]                 # hop 0 prompt + hop 0 output minus last + own prompt
    assert model.inputs[2] == [100, 7, 101, 7, 102]
    assert [e[1] for e in events if e[0] == "start"] == ["text_hop0", "text_hop1", "text_hop2"]


class LastLogitsModel:
    def __init__(self):
        self.seen = None

    def __call__(self, input_ids, use_cache, logits_to_keep):
        self.seen = (input_ids.tolist(), use_cache, logits_to_keep)
        logits = torch.arange(input_ids.shape[1] * 3, dtype=torch.float32).reshape(1, input_ids.shape[1], 3)
        return SimpleNamespace(logits=logits[:, -logits_to_keep:, :])


def test_last_row_full_forward():
    model = LastLogitsModel()
    row = last_row_full_forward(model, [4, 5], "cpu")
    assert model.seen == ([[4, 5]], False, 1)
    assert row.tolist() == [3.0, 4.0, 5.0]


def test_expected_divergence():
    row = {"cache_arm": {"hop_outputs": ["aaa", "abc def", "yes"]},
           "text_arm": {"hop_outputs": ["aaa", "abc xyz", "no"]}}
    to_ids = lambda text: text.split()
    assert expected_divergence(row, to_ids) == (1, 1)
    same = {"cache_arm": {"hop_outputs": ["a", "b c", "d"]}, "text_arm": {"hop_outputs": ["a", "b c", "d"]}}
    assert expected_divergence(same, to_ids) == (None, None)
    only_final = {"cache_arm": {"hop_outputs": ["a", "b", "x y"]}, "text_arm": {"hop_outputs": ["a", "b", "x y ."]}}
    assert expected_divergence(only_final, to_ids) == (2, 2)


def test_last_generated_token_is_not_part_of_the_stream():
    cache_hops = [{"prompt_ids": [1], "gen_ids": [2, 3], "n_gen_in_cache": 1},
                  {"prompt_ids": [4], "gen_ids": [5], "n_gen_in_cache": 0, "injected_len": 2}]
    text_hops = [{"prompt_ids": [1], "gen_ids": [2, 77], "n_gen_in_cache": 1},
                 {"prompt_ids": [4], "gen_ids": [5], "n_gen_in_cache": 0}]
    checks = receiver_stream_checks(cache_hops, text_hops, [[2, 3], [5]], [[2, 77], [5]])
    assert checks[0]["identical"] is True          # the arms differ only in the last token, which is not relayed
    assert checks[0]["upstream_identical"] is False
