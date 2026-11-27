"""Shared helpers for the RLM switch tests (not a test module): a scripted RLM+KV session on the tiny model."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, TemplateTokenizer, STOP_STEP  # noqa: E402
from harness.arm_parity import force_stop_at_step, make_tiny_model  # noqa: E402
from lakv.rlm_repl_kv import RLMKVSession  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
LEGACY_CUE_START = "A sub-call's answer was just added to your context above."
SCRIPT = ["```python\nx = llm_query('what')\nprint('asked')\n```",
          "```python\nfinal_answer(x)\n```", "```python\nfinal_answer(x)\n```"]
PASSAGES = ["[A] Alpha is a thing.", "[B] Beta lives in a city."]
QUESTION = "Where does Beta live?"


def tiny(dtype=torch.float32):
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    force_stop_at_step(model, STOP_IDS["qwen"][0], STOP_STEP)
    return model.to(dtype), TemplateTokenizer("qwen")


def scripted_session(dtype=torch.float32, return_channel="kv", mode="none", **options):
    """A session whose root turns are scripted. Returns (session, the texts it appended with _extend_text)."""
    model, tokenizer = tiny(dtype)
    session = RLMKVSession(model, tokenizer, device="cpu", return_channel=return_channel, causal_audit_mode=mode,
                           max_turns=6, **options)
    calls = {"n": 0}

    def scripted_turn(kv, next_logits, max_new_tokens):
        response = SCRIPT[min(calls["n"], len(SCRIPT) - 1)]
        calls["n"] += 1
        return kv, response, None

    appended = []
    original_extend_text = session._extend_text

    def recording_extend_text(kv, text):
        appended.append(text)
        return original_extend_text(kv, text)

    session._generate_from_primed = scripted_turn
    session._extend_text = recording_extend_text
    return session, appended


