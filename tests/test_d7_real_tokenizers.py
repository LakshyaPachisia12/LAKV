"""The D7 token check (harness/d7_token_check.py): helpers and the check on a fake tokenizer, and on the real Qwen2.5 and Mistral
tokenizers when they are in the local HF cache (tokenizer and config files only; no weights, no network, CPU only; skipped
if absent)."""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, TemplateTokenizer, fake_question  # noqa: E402
from harness.arm_parity import make_tiny_model  # noqa: E402
from harness.d7_token_check import check_turn, find_sublist, first_mismatch, sender_turn_ids  # noqa: E402
from harness.relay_scripts import stub_model  # noqa: E402
from lakv.evaluator import Evaluator  # noqa: E402
from lakv.protocol import ProtocolSwitches  # noqa: E402

SWITCHES = ProtocolSwitches(fix_d3=True, fix_d1_hop0=True, fix_d1_receivers=True, fix_d4=True, fix_d7=True)
MODELS = ["Qwen/Qwen2.5-7B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3"]
SENDER_TEXT = "The supporting sentences are in the passages above. Draft answer: yes."
QUESTIONS = [fake_question(i) for i in range(3)]


def pipelines(model, tokenizer):
    evaluator = Evaluator(model, tokenizer, device="cpu", switches=SWITCHES)
    chain_pipe, _ = evaluator._build_pipeline("A_nopass", None, dataset="hotpotqa", greedy=True)
    text_pipe, _ = evaluator._build_pipeline("text_agent_nopass", None, dataset="hotpotqa", greedy=True)
    return chain_pipe, text_pipe


# ── helpers ─────────────────────────────────────────────────────────────────

def test_find_sublist_returns_every_start_and_nothing_for_an_empty_needle():
    assert find_sublist([1, 2, 3, 1, 2], [1, 2]) == [0, 3]
    assert find_sublist([1, 2, 3], [4]) == []
    assert find_sublist([1, 2, 3], []) == []
    assert find_sublist([1], [1, 2]) == []


def test_first_mismatch_reports_the_longest_matching_prefix():
    assert first_mismatch([1, 2, 3], [9, 1, 2, 7]) == {"matched_tokens": 2, "at": 1}
    assert first_mismatch([5], [1, 2]) == {"matched_tokens": 0, "at": None}


def test_sender_turn_ids_ends_with_the_stop_id_or_is_cut_at_the_cap():
    tokenizer = TemplateTokenizer("qwen")
    natural = sender_turn_ids(tokenizer, "abcdef", stop_id=301)
    assert natural[-1] == 301 and len(natural) == 7
    capped = sender_turn_ids(tokenizer, "abcdef", capped_at=4, stop_id=301)
    assert capped == natural[:4] and 301 not in capped


# ── the check on a fake tokenizer (char-level, so no boundary effects) ──────

@pytest.mark.parametrize("style", ["qwen", "mistral"])
@pytest.mark.parametrize("capped_at", [0, 6])
def test_the_sender_turn_and_its_stop_token_are_the_same_ids_in_both_arms(style, capped_at):
    tokenizer = TemplateTokenizer(style)
    chain_pipe, text_pipe = pipelines(make_tiny_model(VOCAB, STOP_IDS[style]), tokenizer)
    gen_ids = sender_turn_ids(tokenizer, SENDER_TEXT, capped_at=capped_at, stop_id=tokenizer.eos_token_id)
    for question in QUESTIONS:
        result = check_turn(chain_pipe, text_pipe, question, gen_ids)
        assert result["equal"] is True and result["ends_with_stop"] is True
        assert result["cache_segment"][-1] == tokenizer.eos_token_id
        assert len(result["text_input_positions"]) == 1


def test_a_capped_turn_gets_one_extra_stop_token_in_the_cache_arm_and_a_natural_one_does_not():
    tokenizer = TemplateTokenizer("qwen")
    chain_pipe, text_pipe = pipelines(make_tiny_model(VOCAB, STOP_IDS["qwen"]), tokenizer)
    natural = sender_turn_ids(tokenizer, SENDER_TEXT, stop_id=tokenizer.eos_token_id)
    capped = sender_turn_ids(tokenizer, SENDER_TEXT, capped_at=6, stop_id=tokenizer.eos_token_id)
    assert check_turn(chain_pipe, text_pipe, QUESTIONS[0], natural)["cache_segment"] == natural
    assert check_turn(chain_pipe, text_pipe, QUESTIONS[0], capped)["cache_segment"] == capped + [tokenizer.eos_token_id]


def test_the_check_reports_a_difference_when_the_text_arm_does_not_relay_the_stop_token():
    tokenizer = TemplateTokenizer("qwen")
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    evaluator = Evaluator(model, tokenizer, device="cpu", switches=ProtocolSwitches(fix_d3=True))
    chain_pipe, _ = evaluator._build_pipeline("A_nopass", None, dataset="hotpotqa", greedy=True)
    text_pipe, _ = evaluator._build_pipeline("text_agent_nopass", None, dataset="hotpotqa", greedy=True)
    gen_ids = sender_turn_ids(tokenizer, SENDER_TEXT, stop_id=tokenizer.eos_token_id)
    result = check_turn(chain_pipe, text_pipe, QUESTIONS[0], gen_ids)
    assert result["equal"] is False and result["equal_except_first_token"] is False
    assert result["first_difference"]["matched_tokens"] > 0


# ── the real tokenizers ─────────────────────────────────────────────────────

def real_pipelines(model_name):
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        layers = AutoConfig.from_pretrained(model_name, local_files_only=True).num_hidden_layers
        eos = GenerationConfig.from_pretrained(model_name, local_files_only=True).eos_token_id
    except Exception as error:  # not cached on this machine
        pytest.skip(f"{model_name} tokenizer or config is not in the local cache ({type(error).__name__})")
    chain_pipe, text_pipe = pipelines(stub_model(layers, eos), tokenizer)
    return tokenizer, chain_pipe, text_pipe


@pytest.mark.parametrize("capped_at", [0, 12])
def test_qwen_text_arm_input_holds_exactly_the_cache_arms_sender_turn_and_stop_token(capped_at):
    tokenizer, chain_pipe, text_pipe = real_pipelines(MODELS[0])
    gen_ids = sender_turn_ids(tokenizer, SENDER_TEXT, capped_at=capped_at, stop_id=tokenizer.eos_token_id)
    for question in QUESTIONS:
        result = check_turn(chain_pipe, text_pipe, question, gen_ids)
        assert result["equal"] is True
        assert result["cache_segment"][-1] == tokenizer.eos_token_id == 151645


@pytest.mark.parametrize("capped_at", [0, 12])
def test_mistral_text_arm_matches_except_for_the_first_id_of_the_turn(capped_at):
    """Sentencepiece writes the first word of a standalone text as '<space>word' and 'word' right after a newline, so the
    text arm's first id of the turn differs from the cache arm's; every other id, the </s> stop token included, is equal."""
    tokenizer, chain_pipe, text_pipe = real_pipelines(MODELS[1])
    gen_ids = sender_turn_ids(tokenizer, SENDER_TEXT, capped_at=capped_at, stop_id=tokenizer.eos_token_id)
    for question in QUESTIONS:
        result = check_turn(chain_pipe, text_pipe, question, gen_ids)
        assert result["equal"] is False
        assert result["equal_except_first_token"] is True
        assert result["cache_segment"][-1] == tokenizer.eos_token_id == 2


def test_the_real_text_arm_input_has_no_second_bos_for_mistral_and_none_for_qwen():
    for model_name, bos in ((MODELS[0], None), (MODELS[1], 1)):
        tokenizer, chain_pipe, text_pipe = real_pipelines(model_name)
        gen_ids = sender_turn_ids(tokenizer, SENDER_TEXT, stop_id=tokenizer.eos_token_id)
        result = check_turn(chain_pipe, text_pipe, QUESTIONS[0], gen_ids)
        if bos is None:
            assert tokenizer.bos_token_id is None
        else:
            assert result["text_ids"].count(bos) == 1 and result["text_ids"][0] == bos
            assert result["cache_stream"].count(bos) == 1 and result["cache_stream"][0] == bos
