"""scripts/rep_penalty_rerun.py: --pool_hop2_only and --delete_pool_after_cell are pass-through flags, default off.

A whole run on a tiny random-weight model (CPU): the model loader and dataset are replaced; the script's global patches
(prompt logger, penalty on the presets) are undone after each test."""

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, TemplateTokenizer, fake_question  # noqa: E402
from harness.arm_parity import force_stop_at_step, make_tiny_model  # noqa: E402


def load_script():
    spec = importlib.util.spec_from_file_location("rep_penalty_rerun_flags", ROOT / "scripts" / "rep_penalty_rerun.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rp = load_script()


def test_the_new_flags_are_off_by_default_and_reach_the_run_arguments():
    args = rp.parse_args([])
    assert args.pool_hop2_only is False and args.delete_pool_after_cell is False
    run_args = rp.make_run_args(args)
    assert run_args.pool_hop2_only is False and run_args.delete_pool_after_cell is False


def test_the_flags_are_passed_through_when_given():
    args = rp.parse_args(["--pool_hop2_only", "--delete_pool_after_cell"])
    run_args = rp.make_run_args(args)
    assert run_args.pool_hop2_only is True and run_args.delete_pool_after_cell is True


def test_every_other_run_argument_is_unchanged_by_the_new_flags():
    plain = vars(rp.make_run_args(rp.parse_args(["--n", "50"])))
    flagged = vars(rp.make_run_args(rp.parse_args(["--n", "50", "--pool_hop2_only", "--delete_pool_after_cell"])))
    changed = {key for key in plain if plain[key] != flagged[key]}
    assert changed == {"pool_hop2_only", "delete_pool_after_cell"}


@pytest.fixture
def tiny_run_env(monkeypatch):
    """Tiny model and dataset in place of real ones; the script's class-level patches are restored afterwards."""
    import run
    from lakv.evaluator import PRESETS, Evaluator
    from lakv.pipeline import LAKVPipeline

    def fake_loader(model_name, device, attn_implementation="sdpa"):
        model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
        force_stop_at_step(model, STOP_IDS["qwen"][0], 6)
        return model, TemplateTokenizer("qwen")

    monkeypatch.setattr(run, "load_model", fake_loader)
    monkeypatch.setattr(run, "load_dataset_samples",
                        lambda dataset, split, n=None, **k: [{"question": fake_question(i), "answer": "Paris"}
                                                             for i in range(n)])
    monkeypatch.setattr(LAKVPipeline, "run", LAKVPipeline.run)
    monkeypatch.setattr(Evaluator, "_build_pipeline", Evaluator._build_pipeline)
    saved_a = copy.deepcopy(PRESETS["A"])
    yield
    PRESETS["A"] = saved_a


def run_script(tmp_path, *extra):
    torch.manual_seed(0)
    rp.main(["--model", "tiny", "--n", "2", "--length_matched_pool_size", "6", "--device", "cpu",
             "--arms", "real", "wrong", "--output_dir", str(tmp_path / "out"),
             "--donor_pool_dir", str(tmp_path / "pools"), *extra])
    (run_dir,) = list((tmp_path / "out").glob("run_*"))
    return run_dir


def pool_dir(tmp_path):
    return tmp_path / "pools" / "A_nopass" / "length_matched"


def test_with_both_flags_off_the_pool_is_kept_in_the_old_format(tiny_run_env, tmp_path):
    run_script(tmp_path)
    index = json.loads((pool_dir(tmp_path) / "index.json").read_text(encoding="utf-8"))
    assert "hop2_only" not in index and (pool_dir(tmp_path) / "hop1").exists()


def test_pool_hop2_only_writes_no_hop_1_files(tiny_run_env, tmp_path):
    run_script(tmp_path, "--pool_hop2_only")
    index = json.loads((pool_dir(tmp_path) / "index.json").read_text(encoding="utf-8"))
    assert index["hop2_only"] is True and not (pool_dir(tmp_path) / "hop1").exists()


def test_delete_pool_after_cell_removes_the_pool_and_keeps_the_results(tiny_run_env, tmp_path):
    run_dir = run_script(tmp_path, "--pool_hop2_only", "--delete_pool_after_cell")
    assert not (tmp_path / "pools" / "A_nopass").exists()
    saved = json.loads((run_dir / "experiment_results.json").read_text(encoding="utf-8"))
    assert saved["A_nopass_audit_length_matched"]["summary"]["status"] == "completed"
    assert (run_dir / "skipped_questions.json").exists()
