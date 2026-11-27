"""Decision D5 (docs/PROTOCOL_V2.md, --rlm_cue legacy|none|neutral): which sentence, if any, follows a kv splice: the
legacy cue (default), none, or a neutral one that is true in every arm. The text channel never gets a cue (D6 flags it).
Tiny random-weight model on CPU, fp32 and bf16, scripted root turns."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from lakv.rlm_repl_kv import NEUTRAL_DECISION_CUE, RLMKVSession  # noqa: E402
from rlm_scripted import DTYPES, LEGACY_CUE_START, PASSAGES, QUESTION, scripted_session, tiny  # noqa: E402

# ── D5 ──────────────────────────────────────────────────────────────────────

def cue_texts(appended):
    return [text for text in appended if text.startswith(LEGACY_CUE_START) or text == NEUTRAL_DECISION_CUE]


@pytest.mark.parametrize("mode", ["none", "zeroed", "random", "dropped"])
def test_the_legacy_cue_is_the_default_and_follows_the_splice_in_every_kv_arm(mode):
    session, appended = scripted_session(mode=mode)
    session.run(QUESTION, PASSAGES)
    assert len(cue_texts(appended)) == 1 and cue_texts(appended)[0].startswith(LEGACY_CUE_START)


@pytest.mark.parametrize("mode", ["none", "zeroed", "random", "dropped"])
def test_with_the_cue_off_no_cue_token_is_appended_in_any_kv_arm(mode):
    session, appended = scripted_session(mode=mode, cue_variant="none")
    session.run(QUESTION, PASSAGES)
    assert cue_texts(appended) == []
    assert not any("enough information" in text for text in appended)


@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
@pytest.mark.parametrize("mode", ["none", "zeroed", "random", "dropped"])
def test_the_neutral_cue_is_the_same_sentence_in_every_kv_arm(mode, dtype_name):
    session, appended = scripted_session(DTYPES[dtype_name], mode=mode, cue_variant="neutral")
    session.run(QUESTION, PASSAGES)
    assert cue_texts(appended) == [NEUTRAL_DECISION_CUE]


def test_the_neutral_cue_makes_no_claim_about_the_splice():
    assert "added to your context" not in NEUTRAL_DECISION_CUE
    assert NEUTRAL_DECISION_CUE == ("If you now have enough information to answer the question, call final_answer(...) "
                                    "instead of checking more passages.")


def test_the_text_channel_gets_no_cue_in_any_variant():
    for variant in (None, "legacy", "none", "neutral"):
        session, appended = scripted_session(return_channel="text", cue_variant=variant)
        session.run(QUESTION, PASSAGES)
        assert cue_texts(appended) == [], variant


def test_the_legacy_variant_name_turns_the_legacy_cue_on_even_if_kv_decision_cue_is_false():
    session, appended = scripted_session(kv_decision_cue=False, cue_variant="legacy")
    session.run(QUESTION, PASSAGES)
    assert len(cue_texts(appended)) == 1


def test_kv_decision_cue_false_alone_still_means_no_cue():
    session, appended = scripted_session(kv_decision_cue=False)
    session.run(QUESTION, PASSAGES)
    assert cue_texts(appended) == []


def test_an_unknown_cue_variant_is_refused():
    model, tokenizer = tiny()
    with pytest.raises(ValueError, match="cue_variant"):
        RLMKVSession(model, tokenizer, device="cpu", cue_variant="loud")
