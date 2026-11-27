"""B1 stream check on the real Qwen2.5 and Mistral tokenizers, when they are in the local HF cache (tokenizer and config files
only; no weights, no network, CPU only; skipped if absent). It checks the mechanism: the stream is built, decoded with special
tokens kept and encoded again, and the report is well formed. It does NOT assert that the round trip is the identity: that is
what scripts/check_b1_streams.py measures."""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import fake_question  # noqa: E402
from harness.b1_stream_check import check_stream, synthetic_stream  # noqa: E402
from harness.relay_scripts import stub_model  # noqa: E402
from lakv.evaluator import Evaluator  # noqa: E402
from lakv.protocol import ProtocolSwitches  # noqa: E402

MODELS = ["Qwen/Qwen2.5-7B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3"]
SWITCHES = ProtocolSwitches(fix_d3=True, fix_d1_hop0=True, fix_d1_receivers=True, fix_d4=True, b1=True)
TURNS = ["The supporting sentences are in the passages above. Draft answer: Paris.",
         "I checked the draft against the passages and it holds. Verified answer: Paris."]


def real_chain(model_name):
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        layers = AutoConfig.from_pretrained(model_name, local_files_only=True).num_hidden_layers
        eos = GenerationConfig.from_pretrained(model_name, local_files_only=True).eos_token_id
    except Exception as error:
        pytest.skip(f"{model_name} not in the local cache: {error}")
    evaluator = Evaluator(stub_model(layers, eos), tokenizer, device="cpu", switches=SWITCHES)
    chain_pipe, _kind = evaluator._build_pipeline("A_nopass", None, dataset="hotpotqa", greedy=True)
    return tokenizer, chain_pipe


@pytest.mark.parametrize("capped", [False, True])
@pytest.mark.parametrize("model_name", MODELS)
def test_the_real_tokenizer_report_is_well_formed(model_name, capped):
    tokenizer, chain_pipe = real_chain(model_name)
    stream = synthetic_stream(chain_pipe, fake_question(1), TURNS, capped)
    report = check_stream(tokenizer, stream)
    assert report["cache_len"] == len(stream) > 0
    assert report["text_len"] == len(report["again"]) > 0
    assert report["identical"] == (report["first_difference"]["at"] == -1)
    assert stream[-1] == tokenizer.eos_token_id
