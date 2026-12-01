"""On-demand donor pools: rebuilt caches equal the stored ones exactly. Tiny random-weight model, CPU only."""

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, RoundTripTokenizer, fake_question  # noqa: E402
from harness.arm_parity import force_stop_at_step, make_tiny_model  # noqa: E402
from harness.condition_runner import FixedBudgetEvaluator  # noqa: E402
from lakv.on_demand_pool import OnDemandDonorPool, forward_calls  # noqa: E402
from lakv.donor_traces import rebuild_cache  # noqa: E402
from lakv.protocol import resolve_switches  # noqa: E402

N_QUESTIONS = 5
NATURAL_STOP_BUDGET = 12   # the model stops by itself at step 6
CAPPED_BUDGET = 5          # every sender hits its limit


def caches_equal(a, b):
    return len(a) == len(b) and all(torch.equal(ka, kb) and torch.equal(va, vb)
                                    for (ka, va), (kb, vb) in zip(a, b))


def build_pool(tmp_path, kind, style, dtype, budget, b1=False):
    """A pool of the same 5 donor questions, built by the real chain pipeline."""
    model = make_tiny_model(VOCAB, STOP_IDS[style]).to(dtype)
    force_stop_at_step(model, STOP_IDS[style][0], 6)
    evaluator = FixedBudgetEvaluator(model, RoundTripTokenizer(style), "cpu",
                                     resolve_switches("v2", {"b1": b1}), budget, kind)
    pool = evaluator._new_donor_pool(tmp_path / kind, hop2_only=False)
    pipe, _ = evaluator._build_pipeline("A_nopass", None, dataset="hotpotqa", greedy=True, record_audit_pool=pool)
    for index in range(N_QUESTIONS):
        pipe.run(fake_question(index))
    pool.mark_complete()
    return evaluator, pool


@pytest.mark.parametrize("budget", [NATURAL_STOP_BUDGET, CAPPED_BUDGET], ids=["natural_stop", "capped"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("style", ["qwen", "mistral"])
def test_on_demand_caches_equal_stored_caches_exactly_for_5_questions(tmp_path, style, dtype, budget):
    _evaluator, stored = build_pool(tmp_path, "stored", style, dtype, budget)
    evaluator, _pool = build_pool(tmp_path, "on_demand", style, dtype, budget)
    on_demand = evaluator._open_donor_pool(tmp_path / "on_demand")   # reopened from disk, as a resumed run does

    for hop in (1, 2):
        assert on_demand.size(hop) == stored.size(hop) == N_QUESTIONS
        for a, b in zip(stored.entries(hop), on_demand.entries(hop)):
            assert (a["key"], a["len"], a["order"]) == (b["key"], b["len"], b["order"])
            assert caches_equal(stored.load_entry_kv(hop, a["order"], "cpu"),
                                on_demand.load_entry_kv(hop, b["order"], "cpu"))
    assert len(on_demand.rebuilds) == 2 * N_QUESTIONS
    assert all(rebuild["checksum_matches"] for rebuild in on_demand.rebuilds)


def test_no_cache_is_written_to_disk(tmp_path):
    build_pool(tmp_path, "on_demand", "qwen", torch.float32, NATURAL_STOP_BUDGET)
    assert list((tmp_path / "on_demand").rglob("*.calls.json"))
    assert list((tmp_path / "on_demand").rglob("*.pt")) == []


def test_b1_stream_ids_are_the_same_in_both_kinds_of_pool(tmp_path):
    _, stored = build_pool(tmp_path, "stored", "qwen", torch.float32, NATURAL_STOP_BUDGET, b1=True)
    _, on_demand = build_pool(tmp_path, "on_demand", "qwen", torch.float32, NATURAL_STOP_BUDGET, b1=True)
    for hop in (1, 2):
        for entry in stored.entries(hop):
            assert on_demand.load_entry_ids(hop, entry["order"]) == stored.load_entry_ids(hop, entry["order"])


def test_a_single_prefill_is_not_exact_which_is_why_calls_are_replayed(tmp_path):
    """If this ever fails, one prefill has become exact, and the slower replay may not be needed."""
    _, stored = build_pool(tmp_path, "stored", "qwen", torch.float32, NATURAL_STOP_BUDGET)
    evaluator, _ = build_pool(tmp_path, "on_demand", "qwen", torch.float32, NATURAL_STOP_BUDGET)
    pool = evaluator._open_donor_pool(tmp_path / "on_demand")
    entry = pool.entries(1)[0]
    calls = json.loads((pool.dir / entry["path"]).read_text(encoding="utf-8"))
    one_prefill = rebuild_cache(evaluator.model, [sum(calls, [])], "cpu")
    assert not caches_equal(one_prefill, stored.load_entry_kv(1, entry["order"], "cpu"))


def test_a_rebuild_that_differs_is_recorded_and_warned_about(tmp_path, capsys):
    evaluator, pool = build_pool(tmp_path, "on_demand", "qwen", torch.float32, NATURAL_STOP_BUDGET)
    pool.entries(1)[0]["checksum"] += 1
    pool.load_entry_kv(1, 0, "cpu")
    assert pool.rebuilds[-1]["checksum_matches"] is False
    assert "WARNING" in capsys.readouterr().out


def test_forward_calls_split_each_turn_as_the_pipeline_does():
    trace = {0: {"prompt_ids": [1, 2], "gen_ids": [5, 6, 9]},   # stopped by itself (9 is the stop token)
             1: {"prompt_ids": [3], "gen_ids": [7, 8]}}         # hit its limit
    assert forward_calls(trace, 1, [9], 9) == [[1, 2], [5], [6], [9]]
    assert forward_calls(trace, 2, [9], 9) == [[1, 2], [5], [6], [9], [3], [7], [8, 9]]
    assert forward_calls({0: {"prompt_ids": [1], "gen_ids": []}}, 1, [9], 9) == [[1], [9]]


def test_adding_a_donor_without_matching_forward_calls_is_refused(tmp_path):
    pool = OnDemandDonorPool(tmp_path / "pool")
    kv = ((torch.zeros(1, 1, 3, 2), torch.zeros(1, 1, 3, 2)),)
    with pytest.raises(ValueError, match="fix_d3"):
        pool.add(1, "key", kv)
    with pytest.raises(ValueError, match="3 positions"):
        pool.add(1, "key", kv, forward_calls=[[1], [2]])
