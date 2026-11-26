"""CPU tests for harness/disk_usage.py and scripts/disk_usage.py (read-only)."""

import importlib.util
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.disk_usage import (  # noqa: E402
    children_by_size,
    describe_contents,
    format_size,
    format_time,
    largest_files,
    render_root,
    scan,
    top_extensions,
)


def make_tree(base: Path) -> None:
    (base / "pool").mkdir()
    (base / "pool" / "a.pt").write_bytes(b"x" * 5000)
    (base / "pool" / "b.pt").write_bytes(b"x" * 3000)
    (base / "run_1").mkdir()
    (base / "run_1" / "experiment_results.json").write_bytes(b"{}" * 100)
    (base / "notes.md").write_bytes(b"hi")


def test_scan_counts_bytes_files_and_extensions(tmp_path):
    make_tree(tmp_path)
    info = scan(tmp_path)
    assert info["bytes"] == 5000 + 3000 + 200 + 2
    assert info["files"] == 4 and info["skipped"] == 0
    assert info["extensions"][".pt"] == 2 and info["newest"] > 0


def test_scan_of_a_missing_path_is_empty_and_counted(tmp_path):
    info = scan(tmp_path / "missing")
    assert info["bytes"] == 0 and info["files"] == 0 and info["skipped"] == 1


def test_children_by_size_largest_first_and_nothing_changes(tmp_path):
    make_tree(tmp_path)
    before = sorted(os.listdir(tmp_path))
    rows = children_by_size(tmp_path)
    assert [row["name"] for row in rows] == ["pool", "run_1", "notes.md"]
    assert rows[0]["is_dir"] and not rows[2]["is_dir"]
    assert sorted(os.listdir(tmp_path)) == before


def test_largest_files(tmp_path):
    make_tree(tmp_path)
    top = largest_files(tmp_path, 2)
    assert [item["bytes"] for item in top] == [5000, 3000]
    assert top[0]["path"].endswith("a.pt")


def test_describe_contents_and_helpers():
    assert "saved KV caches" in describe_contents(Counter({".pt": 3}), "pool")
    assert "archives (2)" in describe_contents(Counter({".tgz": 2}), "sendback")
    assert "run results" in describe_contents(Counter({".json": 1}), "run_20261111")
    assert describe_contents(Counter({".xyz": 1}), "thing") == "other"
    assert top_extensions(Counter({".pt": 5, ".json": 2}), 1) == ".pt x5"
    assert format_size(2.5e9) == "2.50 GB" and format_size(1500) == "1.50 KB" and format_size(12) == "12 B"
    assert format_time(None) == "-" and len(format_time(1.0e9)) == 10


def test_render_root_lists_rank_share_and_files(tmp_path):
    make_tree(tmp_path)
    rows = children_by_size(tmp_path)
    text = "\n".join(render_root("label", tmp_path, rows, largest_files(tmp_path, 1)))
    assert "## label" in text and "| 1 | `pool` (dir)" in text and "Largest single files" in text


def test_script_main_writes_the_report_and_refuses_to_overwrite(tmp_path):
    spec = importlib.util.spec_from_file_location("disk_usage_script", ROOT / "scripts" / "disk_usage.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    make_tree(tmp_path)
    out = tmp_path.parent / "report_out.md"
    if out.exists():
        out.unlink()
    module.build_report([("test root", tmp_path)], out)
    assert "## test root" in out.read_text(encoding="utf-8")
    try:
        module.build_report([("test root", tmp_path)], out)
        raised = False
    except SystemExit:
        raised = True
    assert raised
    out.unlink()
