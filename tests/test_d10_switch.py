"""Decision D10 (docs/PROTOCOL_V2.md, --fix_d10): in the kv channels llm_query returns a fixed placeholder, not the
child's decoded text, so the root's code cannot pass the child's text to final_answer (which would give a zeroed or
random arm the real answer). Tiny random-weight model on CPU, fp32 and bf16, scripted root turns."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from lakv.rlm_repl_kv import KV_CHANNEL_PLACEHOLDER, RLMKVSession  # noqa: E402
from rlm_scripted import DTYPES, LEGACY_CUE_START, PASSAGES, QUESTION, scripted_session, tiny  # noqa: E402

# ── D10 ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
@pytest.mark.parametrize("mode", ["none", "zeroed", "random", "dropped"])
def test_with_fix_d10_the_kv_channels_final_answer_is_the_placeholder_not_the_childs_text(mode, dtype_name):
    session, _appended = scripted_session(DTYPES[dtype_name], mode=mode, fix_d10=True)
    result = session.run(QUESTION, PASSAGES)
    assert result.child_texts, "the scripted session must have delegated"
    assert result.answer == KV_CHANNEL_PLACEHOLDER
    assert result.answer != result.child_texts[0]


@pytest.mark.parametrize("mode", ["none", "zeroed"])
def test_without_fix_d10_the_childs_text_still_reaches_the_final_answer(mode):
    session, _appended = scripted_session(mode=mode)
    result = session.run(QUESTION, PASSAGES)
    assert result.answer == result.child_texts[0]


def test_the_text_channel_still_returns_the_childs_text_under_fix_d10():
    session, _appended = scripted_session(return_channel="text", fix_d10=True)
    result = session.run(QUESTION, PASSAGES)
    assert result.answer == result.child_texts[0]
    assert result.answer != KV_CHANNEL_PLACEHOLDER


def test_the_placeholder_does_not_depend_on_the_arm():
    answers = {}
    for mode in ("none", "zeroed", "random", "dropped"):
        session, _appended = scripted_session(mode=mode, fix_d10=True)
        answers[mode] = session.run(QUESTION, PASSAGES).answer
    assert set(answers.values()) == {KV_CHANNEL_PLACEHOLDER}


