"""KIVI 4-bit x right-aligned fan-in (docs/reassessment/RESULTS_LOG.md R-067). CPU only.

The _kivi arms quantize each child's cache on its own (B_int4_kivi's scheme), restore it, and merge as before."""

import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from harness.condition_plan import make_plan  # noqa: E402
from harness.fanin_arms import KIVI_MODE, MERGE_KIVI_ARMS, fanin_arm  # noqa: E402
from lakv.evaluator import PRESETS  # noqa: E402
from lakv.kv_compressor import KVCompressor  # noqa: E402
from lakv.recursive_pipeline import (  # noqa: E402
    RecursiveKVPipeline,
    quantize_child_kv,
    right_aligned_extra_shifts,
)
from test_fanin_v2 import make_pipe, passages, question  # noqa: E402
from test_fanin_runner import context, logged_rows, params, run_results  # noqa: E402,F401  (pytest fixture)

THETA = 1e6


def random_kv(length, n_layers=2, heads=2, dim=8, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return tuple((torch.randn(1, heads, length, dim, generator=g).to(dtype),
                  torch.randn(1, heads, length, dim, generator=g).to(dtype)) for _ in range(n_layers))


def test_the_arms_use_the_scheme_of_the_B_int4_kivi_preset():
    assert KIVI_MODE == PRESETS["B_int4_kivi"].compression_mode


def test_each_kivi_arm_is_a_merge_arm_with_compression():
    for arm, (strategy, reverse) in MERGE_KIVI_ARMS.items():
        spec = fanin_arm(arm, "cache")
        assert (spec.merge, spec.reverse_children, spec.compression) == (strategy, reverse, KIVI_MODE)
        assert spec.uses_saved_children and not spec.needs_donor_pool and spec.audit_mode == "none"
        assert make_plan(params(arm=arm)).config_name == f"fanin_cache_{arm}"
    for arm in ("real", "merge_concat", "merge_right_aligned", "merge_right_aligned_rev"):
        assert fanin_arm(arm, "cache").compression is None
    with pytest.raises(NotImplementedError):
        fanin_arm("merge_right_aligned_kivi", "text")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_quantize_child_kv_keeps_shape_and_dtype_changes_values_and_compresses(dtype):
    kv = random_kv(200, heads=4, dim=64, dtype=dtype)
    restored, original, compressed = quantize_child_kv(kv, KIVI_MODE)
    assert len(restored) == len(kv)
    for (k, v), (rk, rv) in zip(kv, restored):
        assert rk.shape == k.shape and rv.shape == v.shape and rk.dtype == dtype and rv.dtype == dtype
        assert not torch.equal(rk, k) and not torch.equal(rv, v)
        assert (rk.float() - k.float()).abs().max() < 1.0     # 16 levels over a few standard deviations
    assert 3.0 < original / compressed <= (4.0 if dtype == torch.bfloat16 else 8.0)


def test_quantize_child_kv_is_exactly_compress_then_decompress():
    kv = random_kv(31)
    compressor = KVCompressor(KIVI_MODE)
    want = compressor.decompress(compressor.compress(kv), device="cpu")
    got, _, _ = quantize_child_kv(kv, KIVI_MODE)
    for (wk, wv), (gk, gv) in zip(want, got):
        assert torch.equal(gk, wk.to(gk.dtype)) and torch.equal(gv, wv.to(gv.dtype))


def test_quantized_right_aligned_attention_does_not_depend_on_the_child_order():
    """Each child is quantized alone, so reversing the children only permutes key slots."""
    kvs = [quantize_child_kv(random_kv(n, seed=n), KIVI_MODE)[0] for n in (5, 9)]
    outs = []
    q = torch.randn(1, 2, 3, 8, generator=torch.Generator().manual_seed(5))
    for order in (kvs, kvs[::-1]):
        lengths = [kv[0][0].shape[2] for kv in order]
        merged = RecursiveKVPipeline.merge_child_kv(order, rope_theta=THETA,
                                                    extra_shifts=right_aligned_extra_shifts(lengths))
        outs.append([torch.nn.functional.scaled_dot_product_attention(q, k, v) for k, v in merged])
    for a, b in zip(*outs):
        assert torch.allclose(a, b, atol=1e-5)


def test_the_pipeline_logs_the_compression_and_the_merged_cache_differs():
    pipe = make_pipe()
    real = pipe.run(question(0), passages(0))
    seen = []
    original_merge = pipe.merge_child_kv

    def spy(kvs, **kwargs):
        merged = original_merge(kvs, **kwargs)
        seen.append(merged)
        return merged
    pipe.merge_child_kv = spy
    plain = pipe.run_merge_from_saved(question(0), real.agents[:2], "right_aligned")
    kivi = pipe.run_merge_from_saved(question(0), real.agents[:2], "right_aligned", compression=KIVI_MODE)
    assert "compression" not in plain.audit_logs[0]          # the unquantized arms log what they always logged
    log = kivi.audit_logs[0]
    assert log["compression"] == KIVI_MODE and 0 < log["compressed_bytes"] < log["original_bytes"]
    assert log["child_cache_lens"] == plain.audit_logs[0]["child_cache_lens"]
    assert not torch.equal(seen[0][0][1], seen[1][0][1])     # the aggregator really got the restored values


def test_the_kivi_arms_run_through_the_harness(context):
    run_results(context, [0, 1], arm="real")
    for arm in MERGE_KIVI_ARMS:
        run_results(context, [0, 1], arm=arm)
        rows = logged_rows(context, arm=arm)
        assert len(rows) == 2
        for row in rows:
            assert row["skip_reason"] is None and row["audit_logs"][0]["compression"] == KIVI_MODE
    for row in logged_rows(context, arm="merge_right_aligned_kivi_rev"):
        assert row["audit_logs"][0]["child_order"] == [1, 0]


def test_the_two_cells_hold_the_pre_registered_arms():
    with open(ROOT / "configs" / "matrix.yaml", encoding="utf-8") as f:
        cells = {c["id"]: c for c in yaml.safe_load(f)["cells"]}
    for cell_id, model in (("kivi_fanin_qwen25_n300", "qwen25"), ("kivi_fanin_qwen3_8b_n300", "qwen3_8b")):
        cell = cells[cell_id]
        assert (cell["model"], cell["layout"], cell["dataset"], cell["n"]) == (model, "fanin", "hotpotqa", 300)
        assert cell["optional"] and cell["arms"][0] == "real"
        assert set(MERGE_KIVI_ARMS) | {"merge_concat", "merge_right_aligned", "merge_right_aligned_rev"} < set(cell["arms"])
