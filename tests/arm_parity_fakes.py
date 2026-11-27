"""Shared fakes for the arm-parity tests (not a test module): template tokenizers and a probe builder."""

import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.arm_parity import STOP_STEP, force_stop_at_step, make_tiny_model, special_token_ids  # noqa: E402

SPECIALS = {
    "qwen": {"<|im_start|>": 300, "<|im_end|>": 301, "<|endoftext|>": 302},
    "mistral": {"<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4},
}
STOP_IDS = {"qwen": [301, 302], "mistral": [2]}
VOCAB = 310
CHAR_OFFSET = 10   # chars map to ord(c) + 10, so they never collide with the special ids above


class TemplateTokenizer:
    """Character-level tokenizer whose chat template imitates Qwen's or Mistral's structure."""

    unk_token_id = 0

    def __init__(self, style: str):
        self.style = style
        self.specials = SPECIALS[style]
        self.eos_token_id = STOP_IDS[style][0]
        # Like the real tokenizers: Mistral has a BOS token, Qwen has none.
        self.bos_token_id = self.specials.get("<s>")
        names = sorted(self.specials, key=len, reverse=True)
        self._split = re.compile("(" + "|".join(re.escape(n) for n in names) + ")")

    def __len__(self):
        return VOCAB

    def convert_tokens_to_ids(self, name: str):
        return self.specials.get(name, self.unk_token_id)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        if self.style == "qwen":
            text = ""
            for message in messages:
                text += f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
            return text + "<|im_start|>assistant\n"
        system = "".join(m["content"] + "\n\n" for m in messages if m["role"] == "system")
        user = "".join(m["content"] for m in messages if m["role"] == "user")
        return f"<s>[INST] {system}{user}[/INST]"

    def _ids(self, text: str) -> List[int]:
        ids: List[int] = []
        for piece in self._split.split(text):
            if piece in self.specials:
                ids.append(self.specials[piece])
            else:
                ids.extend(ord(c) % 250 + CHAR_OFFSET for c in piece)
        return ids

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        ids = self._ids(text)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids])}
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=False, **_ignored):
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        reverse = {v: k for k, v in self.specials.items()}
        pieces = []
        for token_id in ids:
            if token_id in reverse:
                if not skip_special_tokens:
                    pieces.append(reverse[token_id])
            else:
                pieces.append(chr(max(token_id - CHAR_OFFSET, 32)))
        return "".join(pieces)


def fake_question(index: int) -> str:
    """A HotpotQA-shaped question whose length grows with `index`, so donors and targets never match exactly."""
    filler = " ".join(["filler"] * (3 * index + 1))
    return (f"Context:\n[A{index}] Alpha number {index} is a thing that exists. {filler}\n\n"
            f"[B{index}] Beta number {index} lives in a city.\n\nQuestion: Where does Beta {index} live?")


def build_probe_context(style: str):
    """(model, tokenizer, special_ids) for a tiny random model that stops at STOP_STEP like a normal run."""
    tokenizer = TemplateTokenizer(style)
    model = make_tiny_model(VOCAB, STOP_IDS[style])
    force_stop_at_step(model, STOP_IDS[style][0], STOP_STEP)
    return model, tokenizer, special_token_ids(tokenizer)


def fake_generation_config(style: str) -> SimpleNamespace:
    return SimpleNamespace(eos_token_id=STOP_IDS[style])


CJK_BASE = 0x4E00


class RoundTripTokenizer(TemplateTokenizer):
    """A TemplateTokenizer for which decode then encode gives back the same ids, for any id sequence (used by the B1 tests).

    Ids 10..137 are ASCII characters, any other non-special id is its own CJK character, specials are their names; the base
    class's decode is lossy (many ids give a space), so a random generated id would not survive a text relay."""

    def _ids(self, text: str) -> List[int]:
        ids: List[int] = []
        for piece in self._split.split(text):
            if piece in self.specials:
                ids.append(self.specials[piece])
                continue
            for char in piece:
                code = ord(char)
                if code < 128:
                    ids.append(code + CHAR_OFFSET)
                elif CJK_BASE <= code < CJK_BASE + VOCAB:
                    ids.append(code - CJK_BASE)
                else:
                    ids.append(code % 250 + CHAR_OFFSET)
        return ids

    def decode(self, ids, skip_special_tokens=False, **_ignored):
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        reverse = {v: k for k, v in self.specials.items()}
        pieces = []
        for token_id in ids:
            if token_id in reverse:
                if not skip_special_tokens:
                    pieces.append(reverse[token_id])
            elif CHAR_OFFSET <= token_id < CHAR_OFFSET + 128:
                pieces.append(chr(token_id - CHAR_OFFSET))
            else:
                pieces.append(chr(CJK_BASE + token_id))
        return "".join(pieces)
