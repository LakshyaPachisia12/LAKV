"""--delete_pool_after_cell: lakv/pool_cleanup.py and Evaluator._delete_finished_pools. Tiny random-weight model on CPU.

What is checked: a pool this run built is deleted once every config that reads it is saved as completed (and not before);
a reused pool and a crashed or interrupted cell never lose their pool; the default (flag off) deletes nothing; the
deleter refuses anything that is not a length-matched pool directory."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, TemplateTokenizer, fake_question  # noqa: E402
from harness.arm_parity import force_stop_at_step, make_tiny_model  # noqa: E402
from lakv.evaluator import Evaluator  # noqa: E402
from lakv.pool_cleanup import POOL_DIR_NAME, delete_pool_directory, directory_size_bytes  # noqa: E402

WRONG = "A_nopass_audit_length_matched"
LM_CORRUPTION = "A_nopass_audit_lm_trunc10"
DATA = [{"question": fake_question(i), "answer": "Paris"} for i in range(8)]


def make_pool_dir(root: Path, name=POOL_DIR_NAME, with_index=True) -> Path:
    pool = root / "pools" / "A_nopass" / name
    (pool / "hop1").mkdir(parents=True)
    (pool / "hop1" / "0000_x.pt").write_bytes(b"x" * 1000)
    if with_index:
        (pool / "index.json").write_text("{}", encoding="utf-8")
    return pool


# ── the deleter ─────────────────────────────────────────────────────────────

def test_delete_pool_directory_removes_the_pool_and_its_empty_parent_and_reports_the_bytes(tmp_path):
    pool = make_pool_dir(tmp_path)
    size = directory_size_bytes(pool)
    assert size == 1002
    assert delete_pool_directory(pool) == 1002
    assert not pool.exists() and not pool.parent.exists()
    assert (tmp_path / "pools").exists()


def test_delete_pool_directory_keeps_a_parent_that_still_holds_something_else(tmp_path):
    pool = make_pool_dir(tmp_path)
    (pool.parent / "other_pool").mkdir()
    delete_pool_directory(pool)
    assert not pool.exists() and (pool.parent / "other_pool").exists()


@pytest.mark.parametrize("kind", ["wrong_name", "no_index", "missing", "file"])
def test_delete_pool_directory_refuses_anything_else_and_deletes_nothing(tmp_path, kind):
    if kind == "wrong_name":
        target = make_pool_dir(tmp_path, name="rep1p0_pool")
    elif kind == "no_index":
        target = make_pool_dir(tmp_path, with_index=False)
    elif kind == "missing":
        target = tmp_path / "nothing_here" / POOL_DIR_NAME
    else:
        target = tmp_path / POOL_DIR_NAME
        target.write_text("x", encoding="utf-8")
    before = sorted(path.name for path in tmp_path.rglob("*"))
    with pytest.raises(ValueError, match="refusing to delete"):
        delete_pool_directory(target)
    assert sorted(path.name for path in tmp_path.rglob("*")) == before


# ── which config reads which pool ───────────────────────────────────────────

def test_length_matched_and_lm_corruption_arms_share_one_pool_key():
    assert Evaluator._donor_pool_key(WRONG) == ("A_nopass", "length_matched")
    assert Evaluator._donor_pool_key(LM_CORRUPTION) == ("A_nopass", "length_matched")
    assert Evaluator._donor_pool_key("A_nopass") is None
    assert Evaluator._donor_pool_key("A_nopass_audit_dropped") is None
    assert Evaluator._donor_pool_key("A_nopass_audit_matched_passages") == ("A_nopass", "matched_passages")


# ── _delete_finished_pools on its own ───────────────────────────────────────

def evaluator_with_created_pool(pool_dir):
    evaluator = Evaluator.__new__(Evaluator)
    evaluator._created_pool_dirs = {("A_nopass", "length_matched"): pool_dir}
    return evaluator


def write_checkpoint(path: Path, statuses: dict) -> Path:
    path.write_text(json.dumps({cfg: {"summary": {"status": status}} for cfg, status in statuses.items()}),
                    encoding="utf-8")
    return path


def test_the_pool_stays_until_every_config_that_reads_it_is_saved_as_completed(tmp_path):
    pool = make_pool_dir(tmp_path)
    evaluator = evaluator_with_created_pool(pool)
    configs = ["A_nopass", WRONG, LM_CORRUPTION]
    checkpoint = write_checkpoint(tmp_path / "partial.json",
                                  {"A_nopass": "completed", WRONG: "completed", LM_CORRUPTION: "running"})
    evaluator._delete_finished_pools(configs, checkpoint, True)
    assert pool.exists()
    write_checkpoint(checkpoint, {"A_nopass": "completed", WRONG: "completed", LM_CORRUPTION: "completed"})
    evaluator._delete_finished_pools(configs, checkpoint, True)
    assert not pool.exists() and evaluator._created_pool_dirs == {}


def test_a_config_missing_from_the_checkpoint_counts_as_not_saved(tmp_path):
    pool = make_pool_dir(tmp_path)
    evaluator = evaluator_with_created_pool(pool)
    checkpoint = write_checkpoint(tmp_path / "partial.json", {"A_nopass": "completed"})
    evaluator._delete_finished_pools(["A_nopass", WRONG], checkpoint, True)
    assert pool.exists()


def test_with_the_flag_off_nothing_is_deleted(tmp_path):
    pool = make_pool_dir(tmp_path)
    evaluator = evaluator_with_created_pool(pool)
    checkpoint = write_checkpoint(tmp_path / "partial.json", {WRONG: "completed"})
    evaluator._delete_finished_pools([WRONG], checkpoint, False)
    assert pool.exists()


def test_a_pool_that_was_not_created_by_this_run_is_never_deleted(tmp_path):
    pool = make_pool_dir(tmp_path)
    evaluator = Evaluator.__new__(Evaluator)
    evaluator._created_pool_dirs = {}
    checkpoint = write_checkpoint(tmp_path / "partial.json", {WRONG: "completed"})
    evaluator._delete_finished_pools([WRONG], checkpoint, True)
    assert pool.exists()


# ── through run_experiment on a tiny model ──────────────────────────────────

def tiny_evaluator():
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    force_stop_at_step(model, STOP_IDS["qwen"][0], 6)
    return Evaluator(model, TemplateTokenizer("qwen"), device="cpu")


def run(tmp_path, delete, name="out", configs=("A_nopass", WRONG)):
    return tiny_evaluator().run_experiment(
        DATA, None, configs_to_run=list(configs), n_samples=2, output_dir=str(tmp_path / name),
        dataset_name="hotpotqa", greedy=True, length_matched_pool_size=6, donor_pool_dir=str(tmp_path / "pools"),
        delete_pool_after_cell=delete)


def test_the_flag_is_off_by_default_and_the_pool_stays(tmp_path):
    run(tmp_path, delete=False)
    assert (tmp_path / "pools" / "A_nopass" / POOL_DIR_NAME / "index.json").exists()


def test_a_pool_built_by_the_run_is_deleted_after_the_cell_and_the_results_are_kept(tmp_path, capsys):
    results = run(tmp_path, delete=True)
    assert not (tmp_path / "pools" / "A_nopass").exists()
    assert "Deleted the pool" in capsys.readouterr().out
    assert results[WRONG]["summary"]["status"] == "completed"
    saved = json.loads((tmp_path / "out" / "experiment_results.json").read_text(encoding="utf-8"))
    assert saved[WRONG]["summary"]["status"] == "completed" and len(saved[WRONG]["per_sample"]) == 2
    assert (tmp_path / "out" / "skipped_questions.json").exists()


def test_the_checkpoint_on_disk_already_lists_the_cell_as_completed_when_the_pool_is_deleted(tmp_path, monkeypatch):
    import lakv.evaluator as evaluator_module

    seen = {}
    original = evaluator_module.delete_pool_directory

    def recording_delete(directory):
        checkpoint = json.loads((tmp_path / "out" / "experiment_results.partial.json").read_text(encoding="utf-8"))
        seen["status"] = checkpoint[WRONG]["summary"]["status"]
        seen["n_saved"] = len(checkpoint[WRONG]["per_sample"])
        return original(directory)

    monkeypatch.setattr(evaluator_module, "delete_pool_directory", recording_delete)
    run(tmp_path, delete=True)
    assert seen == {"status": "completed", "n_saved": 2}


def test_a_reused_pool_is_not_deleted(tmp_path, capsys):
    run(tmp_path, delete=False, name="first")
    capsys.readouterr()
    run(tmp_path, delete=True, name="second")
    out = capsys.readouterr().out
    assert "Re-using complete length_matched pool" in out and "Deleted the pool" not in out
    assert (tmp_path / "pools" / "A_nopass" / POOL_DIR_NAME / "index.json").exists()


def test_an_interrupted_cell_keeps_its_pool(tmp_path, monkeypatch):
    original = Evaluator._build_pipeline

    def interrupting(self, cfg_name, *args, **kwargs):
        pipe, kind = original(self, cfg_name, *args, **kwargs)
        if cfg_name == WRONG and kwargs.get("record_audit_pool") is None:
            pipe.run = lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt())
        return pipe, kind

    monkeypatch.setattr(Evaluator, "_build_pipeline", interrupting)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, delete=True)
    assert (tmp_path / "pools" / "A_nopass" / POOL_DIR_NAME / "index.json").exists()


def test_configs_that_use_no_pool_delete_nothing_and_do_not_fail(tmp_path):
    results = run(tmp_path, delete=True, configs=("A_nopass", "A_nopass_audit_dropped"))
    assert results["A_nopass_audit_dropped"]["summary"]["status"] == "completed"
