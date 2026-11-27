"""harness/pool_check.py and scripts/check_pool_prefix.py on a tiny model (CPU). The script is never run on real weights
here; its loader and dataset are replaced."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, TemplateTokenizer, fake_question  # noqa: E402
from harness.arm_parity import ARM_CONFIGS, build_probe_pipeline, force_stop_at_step, make_tiny_model  # noqa: E402
from harness.pool_check import (  # noqa: E402
    NORMAL_NAME,
    SLICED_NAME,
    compare_pools,
    delete_created_directories,
    directory_bytes,
    disk_saved,
    prepare_directories,
    run_check,
    tensors_equal,
)
from lakv.causal_audit import DiskKVAuditPool  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def load_script():
    spec = importlib.util.spec_from_file_location("check_pool_prefix_script", ROOT / "scripts" / "check_pool_prefix.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny_maker(dtype=torch.float32):
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    force_stop_at_step(model, STOP_IDS["qwen"][0], 6)
    model = model.to(dtype)

    def make_pipeline(record_pool):
        return build_probe_pipeline(model, TemplateTokenizer("qwen"), ARM_CONFIGS["real"], record_pool=record_pool)

    return make_pipeline


QUESTIONS = [fake_question(i) for i in range(4)]


@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
def test_run_check_finds_the_two_pools_bit_equal_and_smaller(tmp_path, dtype_name):
    result = run_check(tiny_maker(DTYPES[dtype_name]), QUESTIONS, tmp_path)
    assert result["all_bit_equal"] is True and result["n_fallbacks"] == 0
    assert result["n_donors_compared"] == 2 * len(QUESTIONS)
    assert sum(1 for row in result["rows"] if row["sliced"]) == len(QUESTIONS)
    assert 0.25 < result["saved_fraction"] < 0.6
    assert (tmp_path / NORMAL_NAME).exists() and (tmp_path / SLICED_NAME).exists()


def test_delete_created_directories_removes_only_the_two_and_leaves_other_files(tmp_path):
    other = tmp_path / "somebody_elses_pool"
    other.mkdir()
    (other / "keep.pt").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("keep", encoding="utf-8")
    result = run_check(tiny_maker(), QUESTIONS[:2], tmp_path)
    deleted = delete_created_directories(result["dirs"])
    assert len(deleted) == 2
    assert not (tmp_path / NORMAL_NAME).exists() and not (tmp_path / SLICED_NAME).exists()
    assert (other / "keep.pt").exists() and (tmp_path / "notes.txt").exists()


def test_delete_created_directories_refuses_any_other_directory(tmp_path):
    other = tmp_path / "pool"
    other.mkdir()
    with pytest.raises(ValueError, match="not a directory created by this check"):
        delete_created_directories([str(other)])
    assert other.exists()


def test_the_check_refuses_to_start_when_a_directory_already_exists(tmp_path):
    (tmp_path / SLICED_NAME).mkdir()
    with pytest.raises(FileExistsError):
        prepare_directories(tmp_path)
    with pytest.raises(FileExistsError):
        run_check(tiny_maker(), QUESTIONS[:2], tmp_path)
    assert not (tmp_path / NORMAL_NAME).exists()


def test_compare_pools_catches_a_changed_donor(tmp_path):
    result = run_check(tiny_maker(), QUESTIONS[:3], tmp_path)
    assert result["all_bit_equal"] is True
    normal = DiskKVAuditPool.open(tmp_path / NORMAL_NAME)
    sliced = DiskKVAuditPool.open(tmp_path / SLICED_NAME)
    entry = normal._index[2][0]
    path = tmp_path / NORMAL_NAME / entry["path"]
    blob = torch.load(path, weights_only=True)
    blob["kv"][0][0][0, 0, 0, 0] += 1.0
    torch.save(blob, path)
    changed = compare_pools(normal, sliced)
    assert changed["all_bit_equal"] is False
    assert [row["bit_equal"] for row in changed["rows"]].count(False) >= 1


def test_tensors_equal_checks_values_dtype_and_layer_count():
    first = ((torch.ones(1, 2, 3, 4), torch.zeros(1, 2, 3, 4)),)
    assert tensors_equal(first, ((torch.ones(1, 2, 3, 4), torch.zeros(1, 2, 3, 4)),))
    assert not tensors_equal(first, ((torch.ones(1, 2, 3, 4) * 2, torch.zeros(1, 2, 3, 4)),))
    assert not tensors_equal(first, ((torch.ones(1, 2, 3, 4).bfloat16(), torch.zeros(1, 2, 3, 4)),))
    assert not tensors_equal(first, first + first)


def test_disk_saved_arithmetic_and_an_empty_pool():
    saving = disk_saved(10_000_000_000, 5_000_000_000)
    assert saving == {"normal_gb": 10.0, "hop2_only_gb": 5.0, "saved_gb": 5.0, "saved_fraction": 0.5}
    assert disk_saved(0, 0)["saved_fraction"] == 0.0


def test_directory_bytes_counts_only_donor_files(tmp_path):
    (tmp_path / "a.pt").write_bytes(b"12345")
    (tmp_path / "index.json").write_bytes(b"123456789")
    assert directory_bytes(tmp_path) == 5


# ── the script ──────────────────────────────────────────────────────────────

@pytest.fixture
def patched_script(monkeypatch):
    import run

    def fake_loader(model_name, device):
        model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
        force_stop_at_step(model, STOP_IDS["qwen"][0], 6)
        return model, TemplateTokenizer("qwen")

    monkeypatch.setattr(run, "load_model", fake_loader)
    monkeypatch.setattr(run, "load_dataset_samples",
                        lambda dataset, split, n=None, **k: [{"question": fake_question(i), "answer": "x"}
                                                             for i in range(n)])
    return load_script()


def test_the_script_prints_pass_and_the_saving_and_cleans_up_after_itself(patched_script, tmp_path, capsys):
    (tmp_path / "other_pool").mkdir()
    code = patched_script.main(["--donor_pool_dir", str(tmp_path), "--n", "3", "--device", "cpu"])
    out = capsys.readouterr().out
    assert code == 0 and "PASS: 6 donors compared, fallbacks 0" in out and "saved" in out
    assert sorted(path.name for path in tmp_path.iterdir()) == ["other_pool"]


def test_the_script_keeps_its_directories_with_keep(patched_script, tmp_path):
    patched_script.main(["--donor_pool_dir", str(tmp_path), "--n", "2", "--device", "cpu", "--keep"])
    assert (tmp_path / NORMAL_NAME).exists() and (tmp_path / SLICED_NAME).exists()


def test_the_script_defaults_and_protocol_flags(patched_script):
    args = patched_script.parse_args(["--donor_pool_dir", "x"])
    assert args.n == 5 and args.config == "A_nopass" and args.keep is False
    assert patched_script.parse_args(["--donor_pool_dir", "x", "--protocol", "v2"]).protocol == "v2"
