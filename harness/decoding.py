"""Helpers for scripts/decoding_settings.py (tested in tests/test_decoding.py)."""

import re
from typing import Dict, List, Optional

# Keys in run_metadata's decoding_per_config that are expected to differ between arms.
EXPECTED_ARM_KEYS = {"audit_mode"}
GENERATION_CONFIG_KEYS = ("do_sample", "temperature", "top_p", "top_k", "repetition_penalty", "eos_token_id")


def decoding_differences(per_arm: Dict[str, Optional[dict]]) -> List[str]:
    """Keys whose values differ between arms (ignoring audit_mode); arms with no record are listed."""
    problems = []
    recorded = {arm: entry for arm, entry in per_arm.items() if entry is not None}
    for arm, entry in per_arm.items():
        if entry is None:
            problems.append(f"{arm}: no decoding record in run metadata")
    if len(recorded) < 2:
        return problems
    keys = set()
    for entry in recorded.values():
        keys |= set(entry.keys())
    for key in sorted(keys - EXPECTED_ARM_KEYS):
        values = {arm: entry.get(key) for arm, entry in recorded.items()}
        distinct = {repr(v) for v in values.values()}
        if len(distinct) > 1:
            problems.append(f"{key}: {values}")
    return problems


def pick_generation_config(config: dict) -> Dict[str, object]:
    """The decoding-relevant fields of a model's generation_config (missing ones as None)."""
    picked = {}
    for key in GENERATION_CONFIG_KEYS:
        picked[key] = config.get(key)
    return picked


def int_default(source: str, name: str) -> Optional[int]:
    """Default value of `name: int = <value>` in a function signature, or None."""
    match = re.search(rf"{name}\s*:\s*int\s*=\s*(\d+)", source)
    if match is None:
        return None
    return int(match.group(1))


def bool_default(source: str, name: str) -> Optional[bool]:
    match = re.search(rf"{name}\s*:\s*bool\s*=\s*(True|False)", source)
    if match is None:
        return None
    return match.group(1) == "True"


def repetition_penalty_literals(source: str) -> List[float]:
    """Every literal repetition_penalty value written in the source."""
    values = []
    for match in re.finditer(r"repetition_penalty\s*[=:]\s*([0-9.]+)", source):
        values.append(float(match.group(1)))
    return values
