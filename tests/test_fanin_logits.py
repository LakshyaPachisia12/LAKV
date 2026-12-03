"""scripts/check_fanin_logits.py on a tiny random-weight CPU model (the real script needs the GPU and is not run here)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "search"))

from check_fanin_logits import check_question, compare  # noqa: E402
from test_fanin_v2 import make_pipe, passages, question  # noqa: E402


def test_compare_reports_the_largest_difference_and_the_top1_agreement():
    import torch
    first = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    second = torch.tensor([[0.0, 2.0], [0.0, 1.0]])
    result = compare(first, second)
    assert result["last_max_abs_diff"] == 0.0 and result["last_top1_agree"] is True
    assert result["all_max_abs_diff"] == 2.0 and result["all_top1_agree"] == 0.5


def test_check_question_splitting_the_stream_is_float_noise_and_the_lengths_add_up():
    pipe = make_pipe()
    result = check_question(pipe, question(0), passages(0))
    assert result["split_vs_stream"]["all_max_abs_diff"] < 1e-3
    assert result["stream_len"] > result["merged_cache_len"] > 0
    assert set(result["cache_vs_stream"]) == {"last_max_abs_diff", "last_top1_agree", "all_max_abs_diff", "all_top1_agree"}
