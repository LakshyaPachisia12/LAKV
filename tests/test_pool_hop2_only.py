"""Pool option 1 (logs/POOL_DISK_OPTIONS.md): --pool_hop2_only stores only the hop-2 cache and slices hop 1 out of it.

Tiny random-weight model on CPU, fp32 and bf16, Qwen-style and Mistral-style fake tokenizers. What is checked:
- the sliced hop-1 donor is bit-for-bit the separately stored one;
- the index (keys, lengths, orders, order in the list) is the same, so the same donor is chosen for every draw;
- the pool is smaller on disk;
- the fallback when hop 1 is not a prefix of hop 2, re-opening, and a default pool's index being unchanged.
"""

import json
import random
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, TemplateTokenizer, fake_question  # noqa: E402
from harness.arm_parity import ARM_CONFIGS, build_probe_pipeline, force_stop_at_step, make_tiny_model  # noqa: E402
from lakv.causal_audit import DiskKVAuditPool, kv_is_prefix, slice_kv  # noqa: E402
from lakv.evaluator import Evaluator  # noqa: E402
from lakv.protocol import ProtocolSwitches  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
N_CHAINS = 6


class TeePool:
    """Hands every add() to several pools, so they record the very same chains."""

    def __init__(self, *pools):
        self.pools = pools

    def add(self, *args, **kwargs):
        for pool in self.pools:
            pool.add(*args, **kwargs)


def record_both_pools(tmp_path, style="qwen", dtype=torch.float32, switches=ProtocolSwitches()):
    """Run N_CHAINS real chains once; record them into a normal pool and a hop2_only pool at the same time."""
    model = make_tiny_model(VOCAB, STOP_IDS[style])
    force_stop_at_step(model, STOP_IDS[style][0], 6)
    normal = DiskKVAuditPool(tmp_path / "normal")
    sliced = DiskKVAuditPool(tmp_path / "sliced", hop2_only=True)
    pipe = build_probe_pipeline(model.to(dtype), TemplateTokenizer(style), ARM_CONFIGS["real"],
                                record_pool=TeePool(normal, sliced), switches=switches)
    for index in range(N_CHAINS):
        pipe.run(fake_question(index))
    normal.mark_complete()
    sliced.mark_complete()
    return normal, sliced


def directory_bytes(directory):
    return sum(path.stat().st_size for path in Path(directory).rglob("*.pt"))


def pick(pool, agent_idx, entry, rng=None):
    """Load the donor whose length is `entry`'s (tolerance 0, so exactly that entry), excluding a made-up question."""
    kv, log = pool.select_length_matched(agent_idx, "no such question", entry["len"], "cpu", rng=rng, tolerance=0.0)
    return kv, log


def same_tensors(first, second):
    return len(first) == len(second) and all(
        torch.equal(k1, k2) and torch.equal(v1, v2) for (k1, v1), (k2, v2) in zip(first, second))


# ── bit-for-bit equality ────────────────────────────────────────────────────

@pytest.mark.parametrize("style", ["qwen", "mistral"])
@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
def test_the_sliced_hop_1_donor_is_bit_for_bit_the_stored_one(tmp_path, dtype_name, style):
    normal, sliced = record_both_pools(tmp_path, style, DTYPES[dtype_name])
    for agent_idx in (1, 2):
        for entry in normal._index[agent_idx]:
            stored, _ = pick(normal, agent_idx, entry)
            from_slice, _ = pick(sliced, agent_idx, entry)
            assert same_tensors(stored, from_slice), (agent_idx, entry["key"])
            assert stored[0][0].dtype == DTYPES[dtype_name]


def test_with_d3_and_d1_on_the_prefix_property_still_holds(tmp_path):
    switches = ProtocolSwitches(fix_d3=True, fix_d1_hop0=True, fix_d1_receivers=True)
    normal, sliced = record_both_pools(tmp_path, "mistral", torch.float32, switches)
    assert sliced.n_hop2_only_fallbacks == 0
    for entry in normal._index[1]:
        assert same_tensors(pick(normal, 1, entry)[0], pick(sliced, 1, entry)[0])


def test_no_hop_1_file_is_written_and_the_pool_is_smaller(tmp_path):
    normal, sliced = record_both_pools(tmp_path)
    assert len(list((tmp_path / "normal").rglob("*.pt"))) == 2 * N_CHAINS
    assert len(list((tmp_path / "sliced").rglob("*.pt"))) == N_CHAINS
    assert not (tmp_path / "sliced" / "hop1").exists()
    assert directory_bytes(tmp_path / "sliced") < 0.75 * directory_bytes(tmp_path / "normal")
    assert sliced.n_hop2_only_fallbacks == 0


# ── donor choice ────────────────────────────────────────────────────────────

def test_the_index_has_the_same_keys_lengths_orders_and_order_in_the_list(tmp_path):
    normal, sliced = record_both_pools(tmp_path)
    for agent_idx in (1, 2):
        plain = [(e["key"], e["len"], e["order"], e["text"]) for e in normal._index[agent_idx]]
        short = [(e["key"], e["len"], e["order"], e["text"]) for e in sliced._index[agent_idx]]
        assert plain == short


def test_the_same_donor_is_chosen_for_every_draw(tmp_path):
    normal, sliced = record_both_pools(tmp_path)
    rng_normal, rng_sliced = random.Random(7), random.Random(7)
    targets = [e["len"] for e in normal._index[1]] + [e["len"] for e in normal._index[2]]
    for agent_idx, target in [(1, t) for t in targets[:N_CHAINS]] + [(2, t) for t in targets[N_CHAINS:]]:
        for _ in range(3):
            kv_a, log_a = normal.select_length_matched(agent_idx, "x", target, "cpu", rng=rng_normal, tolerance=0.5)
            kv_b, log_b = sliced.select_length_matched(agent_idx, "x", target, "cpu", rng=rng_sliced, tolerance=0.5)
            assert log_a["donor_question_key"] == log_b["donor_question_key"]
            assert log_a["donor_pool_order"] == log_b["donor_pool_order"]
            assert log_a["n_eligible"] == log_b["n_eligible"] and log_a["donor_cache_len"] == log_b["donor_cache_len"]
            assert same_tensors(kv_a, kv_b)
    assert rng_normal.getstate() == rng_sliced.getstate()


# ── bookkeeping ─────────────────────────────────────────────────────────────

def test_a_reopened_pool_remembers_that_it_is_hop2_only_and_still_loads_slices(tmp_path):
    normal, sliced = record_both_pools(tmp_path)
    reopened = DiskKVAuditPool.open(tmp_path / "sliced")
    assert reopened.hop2_only is True and reopened.complete is True
    entry = normal._index[1][0]
    assert same_tensors(pick(normal, 1, entry)[0], pick(reopened, 1, entry)[0])


def test_a_default_pool_writes_no_hop2_only_keys_and_a_hop2_only_pool_does(tmp_path):
    normal, sliced = record_both_pools(tmp_path)
    plain_index = json.loads((tmp_path / "normal" / "index.json").read_text(encoding="utf-8"))
    short_index = json.loads((tmp_path / "sliced" / "index.json").read_text(encoding="utf-8"))
    assert set(plain_index) == {"complete", "index"}
    assert short_index["hop2_only"] is True and short_index["n_hop2_only_fallbacks"] == 0
    assert all("slice_len" not in e for e in plain_index["index"]["1"])
    assert all("slice_len" in e for e in short_index["index"]["1"])


def fake_kv(length, seed, dtype=torch.float32, layers=2):
    generator = torch.Generator().manual_seed(seed)
    return tuple((torch.randn(1, 2, length, 4, generator=generator).to(dtype),
                  torch.randn(1, 2, length, 4, generator=generator).to(dtype)) for _ in range(layers))


def test_when_hop_1_is_not_a_prefix_of_hop_2_it_is_stored_on_its_own(tmp_path):
    pool = DiskKVAuditPool(tmp_path / "p", hop2_only=True)
    pool.add(1, "q", fake_kv(5, seed=1))
    pool.add(2, "q", fake_kv(9, seed=2))
    assert pool.n_hop2_only_fallbacks == 1
    assert (tmp_path / "p" / "hop1").exists()
    kv, _ = pick(pool, 1, pool._index[1][0])
    assert same_tensors(kv, fake_kv(5, seed=1))


def test_a_hop_1_cache_without_a_hop_2_cache_is_stored_when_the_pool_is_completed(tmp_path):
    pool = DiskKVAuditPool(tmp_path / "p", hop2_only=True)
    pool.add(1, "lonely", fake_kv(5, seed=1))
    assert pool.size(1) == 0
    pool.mark_complete()
    assert pool.size(1) == 1
    assert same_tensors(pick(pool, 1, pool._index[1][0])[0], fake_kv(5, seed=1))


def test_a_repeated_key_is_not_added_twice(tmp_path):
    pool = DiskKVAuditPool(tmp_path / "p", hop2_only=True)
    full = fake_kv(9, seed=2)
    prefix = slice_kv(full, 5)
    for _ in range(2):
        pool.add(1, "q", prefix)
        pool.add(2, "q", full)
    assert pool.size(1) == 1 and pool.size(2) == 1


# ── the two helpers ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
def test_kv_is_prefix_and_slice_kv(dtype_name):
    full = fake_kv(9, seed=3, dtype=DTYPES[dtype_name])
    prefix = slice_kv(full, 5)
    assert prefix[0][0].shape[2] == 5 and prefix[0][0].is_contiguous()
    assert kv_is_prefix(prefix, full)
    assert kv_is_prefix(full, full)


def test_kv_is_prefix_refuses_a_changed_value_a_longer_prefix_another_dtype_and_another_layer_count():
    full = fake_kv(9, seed=3)
    changed = tuple((k.clone(), v.clone()) for k, v in slice_kv(full, 5))
    changed[1][1][0, 0, 2, 0] += 1e-6
    assert not kv_is_prefix(changed, full)
    assert not kv_is_prefix(full, slice_kv(full, 5))
    assert not kv_is_prefix(tuple((k.to(torch.bfloat16), v.to(torch.bfloat16)) for k, v in slice_kv(full, 5)), full)
    assert not kv_is_prefix(slice_kv(fake_kv(9, seed=3, layers=1), 5), full)


# ── through the evaluator ───────────────────────────────────────────────────

def run_wrong_arm(tmp_path, hop2_only):
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    force_stop_at_step(model, STOP_IDS["qwen"][0], 6)
    evaluator = Evaluator(model, TemplateTokenizer("qwen"), device="cpu")
    data = [{"question": fake_question(i), "answer": "Paris"} for i in range(8)]
    return evaluator.run_experiment(
        data, None, configs_to_run=["A_nopass_audit_length_matched"], n_samples=2,
        output_dir=str(tmp_path / "out"), dataset_name="hotpotqa", greedy=True, length_matched_pool_size=6,
        donor_pool_dir=str(tmp_path / "pools"), pool_hop2_only=hop2_only)


def test_the_wrong_arm_gives_identical_results_with_and_without_the_option(tmp_path):
    plain = run_wrong_arm(tmp_path / "plain", hop2_only=False)["A_nopass_audit_length_matched"]["per_sample"]
    short = run_wrong_arm(tmp_path / "short", hop2_only=True)["A_nopass_audit_length_matched"]["per_sample"]

    def comparable(samples):
        return [(s["idx"], s.get("skipped"), s["raw_answer"],
                 [(log.get("donor_question_key"), log.get("donor_pool_order")) for log in s["audit_logs"]])
                for s in samples]

    assert comparable(plain) == comparable(short)
    assert any(log.get("donor_question_key") for sample in plain for log in sample["audit_logs"])
    pool_dir = tmp_path / "short" / "pools" / "A_nopass" / "length_matched"
    assert json.loads((pool_dir / "index.json").read_text(encoding="utf-8"))["hop2_only"] is True
    assert not (pool_dir / "hop1").exists()
