"""Helpers for scripts/rep_penalty_rerun.py and scripts/eot_token_test.py.

Tested in tests/test_relay_scripts.py. Nothing here loads model weights.
"""

from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence

import torch

# The three arms of a headline cell in the hidden-passage chain.
CELL_ARMS = {
    "real": "A_nopass",
    "none": "A_nopass_audit_dropped",
    "wrong": "A_nopass_audit_length_matched",
}
PASSAGE_MARKER = "Context:\n"
QUESTION_MARKER = "\n\nQuestion: "


# ── prompts without a model ─────────────────────────────────────────────────


def stub_model(num_layers: int, eos_token_id) -> SimpleNamespace:
    """Just enough of a model for LAKVPipeline.__init__ and _agent_input_ids."""
    config = SimpleNamespace(num_hidden_layers=num_layers)
    generation_config = SimpleNamespace(eos_token_id=eos_token_id)
    return SimpleNamespace(config=config, generation_config=generation_config)


def agent_prompt_texts(pipe, question: str) -> List[str]:
    """The exact chat-templated prompt each agent gets, decoded with special tokens."""
    texts = []
    for agent_idx in range(pipe.config.n_agents):
        ids = pipe._agent_input_ids(question, agent_idx)[0].tolist()
        texts.append(pipe.tokenizer.decode(ids))
    return texts


def abbreviate_passages(text: str, keep: int = 160) -> str:
    """Shorten the passage block of a prompt for printing; everything else is kept."""
    start = text.find(PASSAGE_MARKER)
    if start < 0:
        return text
    body_start = start + len(PASSAGE_MARKER)
    end = text.find(QUESTION_MARKER, body_start)
    if end < 0:
        return text
    body = text[body_start:end]
    if len(body) <= keep:
        return text
    omitted = len(body) - keep
    short_body = body[:keep] + f" [... {omitted} characters of passages omitted in this printout ...]"
    return text[:body_start] + short_body + text[end:]


def question_index_map(samples: Sequence[dict], n_scored: int) -> Dict[str, int]:
    """question text -> index, for the scored questions only (the first n_scored)."""
    mapping = {}
    for idx, sample in enumerate(samples[:n_scored]):
        mapping[sample["question"]] = idx
    return mapping


# ── repetition penalty ──────────────────────────────────────────────────────


def set_repetition_penalty(presets: dict, base_names: Iterable[str], value: float) -> None:
    """Set repetition_penalty on the named presets (every config built from them inherits it)."""
    for name in base_names:
        preset = presets[name]
        kwargs = dict(preset.generation_kwargs)
        kwargs["repetition_penalty"] = value
        preset.generation_kwargs = kwargs


# ── end-of-turn token ───────────────────────────────────────────────────────


def eot_to_append(gen_ids: Sequence[int], eos_ids: Iterable[int]) -> Optional[int]:
    """The sender's end-of-turn token if its turn ended on one, else None."""
    if len(gen_ids) == 0:
        return None
    last = gen_ids[-1]
    if last in set(eos_ids):
        return last
    return None


def needs_eot_append(cache_len: int, injected_len: int, prompt_len: int, n_gen: int) -> bool:
    """True if the cache lacks the turn's last generated token (the usual case).

    The pipeline feeds back every generated token except the last one, so the
    cache normally holds injected + prompt + (n_gen - 1) tokens. If it already
    holds all n_gen, nothing is appended. Any other length is a bug.
    """
    without_last = injected_len + prompt_len + n_gen - 1
    if cache_len == without_last:
        return True
    if cache_len == without_last + 1:
        return False
    raise ValueError(f"unexpected cache length {cache_len}: expected {without_last} or {without_last + 1}")


def append_token_to_cache(model, kv_tuple, token_id: int, device, to_tuple, to_dynamic_cache):
    """Run one token through the model on top of kv_tuple; return the longer cache.

    to_tuple / to_dynamic_cache are LAKVPipeline's own converters, passed in so this
    uses exactly the pipeline's cache format.
    """
    cache_len = int(kv_tuple[0][0].shape[2])
    cache = to_dynamic_cache(kv_tuple)
    ids = torch.tensor([[token_id]], device=device)
    positions = torch.tensor([[cache_len]], device=device)
    mask = torch.ones((1, cache_len + 1), dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids=ids, past_key_values=cache, position_ids=positions,
                    attention_mask=mask, use_cache=True)
    return to_tuple(out.past_key_values)
