"""The question offset of the confirmatory delegation cells, the cloud cells, and the Modal runner's pure helpers."""

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
for folder in ("", "scripts", "search"):
    sys.path.insert(0, str(ROOT / folder))

from run_matrix import cell_question_ids  # noqa: E402

CELLS = {c["id"]: c for c in yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text(encoding="utf-8"))["cells"]}
CONFIRM = ("deleg2_c_confirm_mistral", "deleg2_c_confirm_qwen3_8b")
CLOUD = ("b1_llama31_hotpot", "p2_fanin_merge_llama31_n300", "b1_qwen25_14b_hotpot", "p2_fanin_merge_qwen25_14b_n300")


@pytest.mark.parametrize("cell_id", CONFIRM)
def test_confirmatory_cells_use_only_fresh_questions(cell_id):
    cell = CELLS[cell_id]
    assert cell_question_ids(cell) == list(range(100, 300))
    assert cell["arms"] == ["real", "real_top10_ctx", "real_prefix", "none"]


def test_a_cell_without_an_offset_takes_the_first_n():
    assert cell_question_ids(CELLS["deleg2_c_mistral_hotpot"]) == list(range(100))


def test_an_offset_past_the_test_questions_is_refused():
    with pytest.raises(ValueError, match="past the end"):
        cell_question_ids({"id": "x", "dataset": "hotpotqa", "n": 200, "offset": 150})


@pytest.mark.parametrize("model", ["Llama-3.1-8B-Instruct", "Qwen2.5-14B-Instruct"])
def test_cloud_models_have_the_preregistered_settings(model):
    frozen = json.loads((ROOT / "configs" / "frozen" / f"{model}.json").read_text(encoding="utf-8"))
    for relay in ("text", "cache"):
        assert (frozen[relay]["prompt_template"], frozen[relay]["max_new_tokens"], frozen[relay]["few_shot"]) == \
            ("v2_neutral_c", 512, 0)


def test_the_cloud_cells_exist():
    assert all(cell_id in CELLS and CELLS[cell_id]["n"] == 300 for cell_id in CLOUD)


def test_modal_runner_sends_each_cell_to_its_gpu_and_refuses_local_models():
    pytest.importorskip("modal")
    import modal_runner
    assert modal_runner.group_by_gpu(list(modal_runner.CLOUD_CELLS), CELLS) == {
        "L40S": list(CLOUD[:2]), "A100-80GB": list(CLOUD[2:])}
    with pytest.raises(SystemExit):
        modal_runner.group_by_gpu(["b1_qwen25"], CELLS)
