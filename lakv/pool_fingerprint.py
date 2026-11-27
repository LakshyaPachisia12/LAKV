"""Fingerprint of a length-matched donor pool: what a pool was built from, so a pool is never reused for another setup.

Before this, a pool was reused when it was marked complete and had the requested number of donors; it did not matter
which model, dataset, penalty, prompts or protocol switches had produced its caches. The fingerprint is written into the
pool directory (fingerprint.json) when the pool is created and compared when a pool is about to be reused.

What goes in: the model (name, dtype), the tokenizer, the dataset and its held-out questions (a digest of their texts, so
the slice is part of it), the pool key, the repetition penalty and sampling mode, the intermediate token budget, the system
prompts (digest), the protocol switches that change the cached tokens (D3, D1, D4), and the number of donors.
Switches that do not change a chain's tokens (D2, D11, D9) are left out on purpose: a pool built for one is valid for the
others (docs/PROTOCOL_V2.md, section 3, pilots 4 to 6).
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

FINGERPRINT_NAME = "fingerprint.json"
FINGERPRINT_VERSION = 1
CONTENT_SWITCHES = ("fix_d3", "fix_d1_hop0", "fix_d1_receivers", "fix_d4")


class PoolFingerprintError(ValueError):
    """A pool cannot be reused: its fingerprint differs from what this run needs, or it has none."""


def digest_texts(texts: Sequence[str]) -> str:
    """A short, stable digest of a list of texts (system prompts, held-out questions)."""
    separator = "\n\x00\n"
    joined = f"{len(texts)}{separator}" + separator.join(texts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def tokenizer_summary(tokenizer) -> Dict[str, object]:
    """What identifies a tokenizer for caching purposes: class, name, size, special ids, chat template."""
    try:
        size = len(tokenizer)
    except TypeError:
        size = None
    template = getattr(tokenizer, "chat_template", None)
    return {"class": type(tokenizer).__name__, "name_or_path": getattr(tokenizer, "name_or_path", None),
            "size": size, "bos_token_id": getattr(tokenizer, "bos_token_id", None),
            "eos_token_id": getattr(tokenizer, "eos_token_id", None),
            "chat_template_digest": digest_texts([template]) if isinstance(template, str) else None}


def build_fingerprint(model, tokenizer, dataset_name: str, pool_key: str, pipeline_config, switches,
                      held_out_questions: Sequence[str], n_donors: int, held_out_start: int = 0) -> Dict[str, object]:
    """The fingerprint of the pool this run needs. `pipeline_config` is the chain pipeline's PipelineConfig.

    held_out_start is the index of the first held-out question (the number of scored questions): a pool built from
    questions 100 to 199 is not valid for a run that scores questions 0 to 299."""
    generation = dict(getattr(pipeline_config, "generation_kwargs", {}) or {})
    fingerprint = {
        "version": FINGERPRINT_VERSION,
        "model": getattr(getattr(model, "config", None), "_name_or_path", None),
        "dtype": str(getattr(model, "dtype", None)),
        "tokenizer": tokenizer_summary(tokenizer),
        "dataset": dataset_name,
        "pool_key": pool_key,
        "repetition_penalty": generation.get("repetition_penalty"),
        "do_sample": generation.get("do_sample"),
        "intermediate_max_new_tokens": getattr(pipeline_config, "intermediate_max_new_tokens", None),
        "system_prompts_digest": digest_texts(list(getattr(pipeline_config, "system_prompts", None) or [])),
        "switches": {name: bool(getattr(switches, name, False)) for name in CONTENT_SWITCHES},
        "n_donors": int(n_donors),
        "held_out_start": int(held_out_start),
        "held_out_questions_digest": digest_texts(list(held_out_questions)),
    }
    if getattr(switches, "b1", False):
        fingerprint["b1_stream_ids"] = True   # the pool also holds each donor stream's token ids (a pool without them is refused)
    return fingerprint


def write_fingerprint(directory: Path, fingerprint: Dict[str, object]) -> None:
    (Path(directory) / FINGERPRINT_NAME).write_text(json.dumps(fingerprint, indent=2, sort_keys=True), encoding="utf-8")


def read_fingerprint(directory: Path) -> Optional[Dict[str, object]]:
    """The fingerprint stored in a pool directory, or None for a pool made before fingerprints existed."""
    path = Path(directory) / FINGERPRINT_NAME
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint_differences(expected: Dict[str, object], found: Dict[str, object]) -> List[str]:
    """One line per field that differs, naming both values. Nested dictionaries are compared field by field."""
    lines: List[str] = []
    for key in sorted(set(expected) | set(found)):
        wanted, stored = expected.get(key), found.get(key)
        if isinstance(wanted, dict) and isinstance(stored, dict):
            for sub_key in sorted(set(wanted) | set(stored)):
                if wanted.get(sub_key) != stored.get(sub_key):
                    lines.append(f"{key}.{sub_key}: this run needs {wanted.get(sub_key)!r}, the pool has "
                                 f"{stored.get(sub_key)!r}")
        elif wanted != stored:
            lines.append(f"{key}: this run needs {wanted!r}, the pool has {stored!r}")
    return lines


def check_pool_fingerprint(directory: Path, expected: Dict[str, object], accept_unfingerprinted: bool = False) -> None:
    """Raise PoolFingerprintError unless the pool in `directory` may be reused for the run that needs `expected`."""
    found = read_fingerprint(directory)
    if found is None:
        if accept_unfingerprinted:
            print(f"[Evaluator] WARNING: reusing {directory}, which has no fingerprint "
                  f"(--accept_unfingerprinted_pool); nothing checks that it matches this run")
            return
        raise PoolFingerprintError(
            f"the pool in {directory} has no {FINGERPRINT_NAME} (it was built before fingerprints existed), so it "
            f"cannot be checked against this run. Rebuild it in a new --donor_pool_dir, or pass "
            f"--accept_unfingerprinted_pool if you know it matches.")
    differences = fingerprint_differences(expected, found)
    if differences:
        raise PoolFingerprintError(
            f"the pool in {directory} was built for a different setup and is not reused:\n  "
            + "\n  ".join(differences)
            + "\nUse another --donor_pool_dir (nothing was deleted).")


def differs_only_in_donor_count(expected: Dict[str, object], found: Dict[str, object]) -> bool:
    """True when the two fingerprints agree on everything except how many donors there are.

    A different number of donors also changes the digest of the held-out questions (a longer slice), so that digest may
    differ too; where the slice starts, the dataset and every other field must be equal."""
    lines = fingerprint_differences(expected, found)
    return all(line.startswith(("n_donors:", "held_out_questions_digest:")) for line in lines)
