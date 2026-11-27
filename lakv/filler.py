"""Filler caches for the none_filler arms (docs/PROTOCOL_V2.md, decision D2).

The plain none arm gives a receiver no cache, so its prompt starts at position 0, while the real arm's receiver prompt
starts after the relayed cache. A none_filler arm gives the receiver a cache of neutral filler tokens with the same
length as the real arm's cache for that question and hop, so the receiver prompt starts at the same position.

Two fillers (the doc says two are tested; which two is an implementation choice, recorded here):
- filler_a: a short neutral English sentence, repeated;
- filler_b: a single newline token, repeated (the least informative text there is).
A filler stream starts with the BOS token when the tokenizer has one (Mistral), as a cache that precedes a prompt
should: under D3 the prompt that follows it carries no BOS of its own.
"""

from typing import List, Optional

FILLER_TEXTS = {
    "filler_a": "This text is a neutral placeholder and carries no information about any question. ",
    "filler_b": "\n",
}
FILLER_MODES = tuple(FILLER_TEXTS)
FILLER_SUFFIXES = {f"_audit_{mode}": mode for mode in FILLER_MODES}


def filler_real_config(cfg_name: str) -> Optional[str]:
    """The real arm a filler config is measured against ("A_nopass_audit_filler_a" -> "A_nopass"), or None."""
    for suffix in FILLER_SUFFIXES:
        if cfg_name.endswith(suffix):
            return cfg_name[: -len(suffix)]
    return None


def filler_token_ids(tokenizer, mode: str, length: int) -> List[int]:
    """Exactly `length` token ids of filler text `mode`, starting with BOS when the tokenizer has one."""
    if mode not in FILLER_TEXTS:
        raise ValueError(f"unknown filler {mode!r}; have {FILLER_MODES}")
    if length <= 0:
        return []
    unit = list(tokenizer(FILLER_TEXTS[mode], add_special_tokens=False)["input_ids"])
    if len(unit) == 0:
        raise ValueError(f"filler {mode!r} encodes to no tokens")
    ids: List[int] = []
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is not None:
        ids.append(bos_id)
    while len(ids) < length:
        ids.extend(unit)
    return ids[:length]


def check_filler_order(configs_to_run: List[str], already_run: List[str]) -> None:
    """Every filler config needs its real arm to run before it (its lengths come from the real arm's records)."""
    seen = set(already_run)
    for cfg_name in configs_to_run:
        real_config = filler_real_config(cfg_name)
        if real_config is not None and real_config not in seen:
            raise ValueError(f"{cfg_name} needs the real arm {real_config} to run first: put {real_config} "
                             f"before it in --configs")
        seen.add(cfg_name)


def real_arm_cache_lengths(real_cell: Optional[dict], idx: int) -> Optional[List[Optional[int]]]:
    """The cache length per hop that the real arm handed its receivers on question `idx`, or None if not recorded."""
    if real_cell is None:
        return None
    for sample in real_cell["per_sample"]:
        if sample["idx"] == idx and not sample.get("skipped") and sample.get("relay_cache_lens") is not None:
            return list(sample["relay_cache_lens"])
    return None
