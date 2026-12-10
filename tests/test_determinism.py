"""harness/determinism.py and its use by the runners (CPU only)."""

import functools
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, RoundTripTokenizer, fake_question  # noqa: E402
from harness import condition_runner as runner  # noqa: E402
from harness import determinism, fanin_runner  # noqa: E402
from harness.arm_parity import force_stop_at_step, make_tiny_model  # noqa: E402
from harness.condition_plan import make_plan  # noqa: E402


@pytest.fixture
def restore_torch_state():
    before = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
              torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    yield
    torch.use_deterministic_algorithms(before[0], warn_only=before[1])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = before[2], before[3]


def test_enable_deterministic_sets_the_delegation_scripts_settings(restore_torch_state, monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    torch.use_deterministic_algorithms(False)
    determinism.enable_deterministic()
    assert determinism.determinism_settings() == {
        "deterministic_algorithms": True, "warn_only": True, "cudnn_deterministic": True, "cudnn_benchmark": False,
        "cublas_workspace_config": ":4096:8"}


def test_enable_deterministic_keeps_a_workspace_setting_the_caller_already_made(restore_torch_state, monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    determinism.enable_deterministic()
    assert determinism.determinism_settings()["cublas_workspace_config"] == ":16:8"


def test_determinism_settings_report_the_state_in_force_not_the_request(restore_torch_state):
    torch.use_deterministic_algorithms(False)
    assert determinism.determinism_settings()["deterministic_algorithms"] is False


def tiny_context(tmp_path):
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    force_stop_at_step(model, STOP_IDS["qwen"][0], 6)
    data = [{"question": fake_question(i), "answer": "Paris", "gold_titles": ["A", "B"],
             "passages": [f"[T{i}{j}] Alpha {i} text {j}." for j in range(10)]} for i in range(3)]
    return runner.RunContext(model=model, tokenizer=RoundTripTokenizer("qwen"), data=data, device="cpu",
                             log_root=tmp_path / "logs", pool_root=tmp_path / "pools", donor_start=2, donor_count=1)


@pytest.mark.parametrize("layout", ["chain", "fanin"])
def test_run_on_real_harness_turns_determinism_on_and_every_row_records_it(tmp_path, monkeypatch, restore_torch_state, layout):
    context = tiny_context(tmp_path)
    torch.use_deterministic_algorithms(False)
    monkeypatch.setattr(runner, "load_model_once", lambda name: (context.model, context.tokenizer))
    monkeypatch.setattr(runner, "load_data", lambda dataset: context.data)
    monkeypatch.setattr(fanin_runner, "load_fanin_data", lambda *args: context.data)
    monkeypatch.setattr(runner, "RunContext", functools.partial(
        runner.RunContext, device="cpu", log_root=context.log_root, pool_root=context.pool_root))
    params = {"model": "org/tiny", "dataset": "hotpotqa", "layout": layout, "relay": "cache", "arm": "none",
              "prompt_template": "v2_neutral_b", "max_new_tokens": 8, "few_shot": 0}
    runner.run_on_real_harness(params, [0], 0)
    row = runner.read_log(runner.condition_log_path(make_plan(params), 0, context.log_root))[0]
    assert row["determinism"]["deterministic_algorithms"] is True
    assert row["determinism"]["cudnn_deterministic"] is True and row["determinism"]["cudnn_benchmark"] is False
    assert row["determinism"]["cublas_workspace_config"] == os.environ["CUBLAS_WORKSPACE_CONFIG"]


def test_run_matrix_sets_the_workspace_variable_before_it_imports_anything_else():
    source = (ROOT / "scripts" / "run_matrix.py").read_text(encoding="utf-8")
    assert source.index('os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG"') < source.index("import yaml")
