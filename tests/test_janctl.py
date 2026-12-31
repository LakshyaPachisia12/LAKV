"""The January 2027 control cells: the none_filler arm of the matrix runner, and the two Modal cells."""
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from harness.condition_plan import make_plan  # noqa: E402
from test_condition_runner import context, params, rows, run  # noqa: E402,F401


def test_filler_arm_gets_the_real_arms_cache_lengths(context):  # noqa: F811
    run(context, [2, 0])
    run(context, [0, 2], arm="none_filler")
    real = {row["qid"]: row["relay_cache_lens"] for row in rows(context)}
    for row in rows(context, arm="none_filler"):
        handed = [log["filler_len"] for log in row["audit_logs"]]
        assert handed == [length for length in real[row["qid"]] if length]
        assert len(handed) == 2


def test_filler_arm_refuses_to_run_before_the_real_arm(context):  # noqa: F811
    with pytest.raises(RuntimeError, match="run the real cache arm first"):
        run(context, [0], arm="none_filler")


def test_filler_arm_needs_hidden_passages():
    with pytest.raises(NotImplementedError):
        make_plan(params(arm="none_filler", hidden_gold=0))


def test_the_two_cells_map_to_the_intended_configs():
    matrix = yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text(encoding="utf-8"))
    cells = {cell["id"]: cell for cell in matrix["cells"]}
    names = {}
    for cell_id in ("janctl_hidden_qwen25", "janctl_visible_qwen25"):
        cell = cells[cell_id]
        names[cell_id] = [make_plan(params(arm=arm, **cell.get("overrides", {}))).config_name for arm in cell["arms"]]
    assert names["janctl_hidden_qwen25"] == ["A_nopass", "A_nopass_audit_dropped", "A_nopass_audit_filler_a"]
    assert names["janctl_visible_qwen25"] == ["A", "A_audit_dropped"]
