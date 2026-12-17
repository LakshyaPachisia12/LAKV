"""R-071 to R-073 (pre-registered 2026-12-14): the K = 4 token-cap control, merge_reencode at K = 3/4, and the KIVI ablation arms. CPU only."""

import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from harness.condition_plan import make_plan  # noqa: E402
from harness.fanin_arms import KIVI_MODE, MERGE_ABLATE_ARMS, fanin_arm  # noqa: E402
from lakv.recursive_pipeline import quantize_child_kv  # noqa: E402
from test_fanin_v2 import make_pipe, passages, question  # noqa: E402
from test_fanin_runner import context, logged_rows, params, run_results  # noqa: E402,F401  (pytest fixture)


def random_kv(length, n_layers=2, heads=2, dim=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple((torch.randn(1, heads, length, dim, generator=g), torch.randn(1, heads, length, dim, generator=g))
                 for _ in range(n_layers))


def cells():
    with open(ROOT / "configs" / "matrix.yaml", encoding="utf-8") as f:
        return {c["id"]: c for c in yaml.safe_load(f)["cells"]}


def test_k_only_changes_only_the_keys_and_v_only_only_the_values():
    kv = random_kv(40, heads=4, dim=64)
    full, original, compressed = quantize_child_kv(kv, KIVI_MODE)
    k_only, o1, c1 = quantize_child_kv(kv, KIVI_MODE + ":k_only")
    v_only, o2, c2 = quantize_child_kv(kv, KIVI_MODE + ":v_only")
    assert (o1, c1) == (original, compressed) == (o2, c2)           # the byte counts are the full quantization's
    for (k, v), (fk, fv), (kk, kv_), (vk, vv) in zip(kv, full, k_only, v_only):
        assert torch.equal(kk, fk) and torch.equal(kv_, v)          # k_only: restored keys, untouched values
        assert torch.equal(vk, k) and torch.equal(vv, fv)           # v_only: untouched keys, restored values
        assert not torch.equal(kk, k) and not torch.equal(vv, v)


def test_an_unknown_component_is_refused():
    with pytest.raises(ValueError):
        quantize_child_kv(random_kv(8), KIVI_MODE + ":q_only")


def test_int8_is_closer_to_the_original_than_4_bit():
    kv = random_kv(64, heads=4, dim=64)
    err = {}
    for mode in ("uniform_int8", KIVI_MODE):
        restored, _, _ = quantize_child_kv(kv, mode)
        err[mode] = max((rk - k).abs().max().item() for (k, _), (rk, _) in zip(kv, restored))
    assert err["uniform_int8"] < err[KIVI_MODE] / 4


def test_each_ablation_arm_right_aligns_with_its_own_compression():
    r073 = ("merge_right_aligned_int8", "merge_right_aligned_kivi_konly", "merge_right_aligned_kivi_vonly")
    assert {arm: MERGE_ABLATE_ARMS[arm] for arm in r073} == {"merge_right_aligned_int8": "uniform_int8",
                                                            "merge_right_aligned_kivi_konly": KIVI_MODE + ":k_only",
                                                            "merge_right_aligned_kivi_vonly": KIVI_MODE + ":v_only"}
    for arm, mode in MERGE_ABLATE_ARMS.items():
        spec = fanin_arm(arm, "cache")
        assert (spec.merge, spec.compression, spec.reverse_children) == ("right_aligned", mode, False)
        assert spec.uses_saved_children and not spec.needs_donor_pool
        assert make_plan(params(arm=arm)).config_name == f"fanin_cache_{arm}"
        with pytest.raises(NotImplementedError):
            fanin_arm(arm, "text")


def test_the_ablation_arms_run_through_the_harness(context):
    run_results(context, [0, 1], arm="real")
    for arm, mode in MERGE_ABLATE_ARMS.items():
        run_results(context, [0, 1], arm=arm)
        rows = logged_rows(context, arm=arm)
        assert len(rows) == 2
        for row in rows:
            assert row["skip_reason"] is None and row["audit_logs"][0]["compression"] == mode


def test_the_pipeline_accepts_a_component_suffix():
    pipe = make_pipe()
    real = pipe.run(question(0), passages(0))
    out = pipe.run_merge_from_saved(question(0), real.agents[:2], "right_aligned", compression=KIVI_MODE + ":v_only")
    assert out.audit_logs[0]["compression"] == KIVI_MODE + ":v_only"


def test_the_new_cells_hold_the_pre_registered_arms_and_settings():
    c = cells()
    for model, name in (("qwen3_8b", "qwen3_8b"), ("mistral", "mistral")):
        cell = c[f"ctrl512_fanin_k4_{name}_n100"]
        assert (cell["model"], cell["layout"], cell["dataset"], cell["n"]) == (model, "fanin", "hotpotqa", 100)
        assert cell["overrides"] == {"n_children": 4, "max_new_tokens": 512}
        assert cell["arms"] == ["real", "merge_concat", "merge_right_aligned", "real@text"] and cell["optional"]
    for model in ("qwen25", "qwen3_8b"):
        for k in (3, 4):
            cell = c[f"reencode_k{k}_{model}_n100"]
            assert cell["arms"] == ["merge_reencode"] and cell["overrides"] == {"n_children": k}
            real = c[f"p2_fanin_k{k}_{model}_n100"]            # the real arm whose children it replays: same model, K, no budget override
            assert real["overrides"] == {"n_children": k} and real["model"] == cell["model"] and cell["n"] == real["n"]
    cell = c["kivi_ablate_qwen3_8b_n300"]
    assert cell["arms"] == list(MERGE_ABLATE_ARMS)[:3] and cell["n"] == 300 and cell["model"] == "qwen3_8b"
    assert "overrides" not in cell      # same settings as kivi_fanin_qwen3_8b_n300, so the same saved children
