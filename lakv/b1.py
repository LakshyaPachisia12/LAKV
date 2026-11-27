"""B1, step 1 (logs/B1_DESIGN.md): the text-stream relay, two-channel donor eligibility and the shared donor record.

B1 compares a relayed cache with the same material relayed as text. The cache stands for a STREAM of token ids: every earlier
sender's prompt, generated tokens and stop token (D3). The text-stream arm gives the receiver that stream decoded to text and
encoded again, followed by the receiver's own prompt, so the format is the same in both channels.

A wrong arm replaces the stream with a donor chain's stream. The donor for a question and hop is chosen ONCE, from the real cache
arm's lengths, and written to a donor record that both the wrong cache arm and the wrong text arm read, so the two arms carry the
same donor. A donor is eligible only if both its cache length and its re-encoded text length are within the tolerance of the real
arm's. Everything here is plain functions and one small class; nothing loads a model.
"""

import json
import random as _random_module
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from lakv.cache_corruption import stable_seed
from lakv.causal_audit import LENGTH_MATCH_TOLERANCE, DonorUnavailable
from lakv.protocol import relayed_turn_ids

TEXT_STREAM_MARK = "_text"


def split_text_stream(cfg_name: str) -> Tuple[str, bool]:
    """("A_nopass_text_audit_length_matched") -> ("A_nopass_audit_length_matched", True); other names unchanged, False.

    Only chain configs starting with "A" can be text-stream arms; "text_agent..." is a different, older text relay."""
    if not cfg_name.startswith("A") or cfg_name.startswith("text_agent"):
        return cfg_name, False
    if TEXT_STREAM_MARK + "_audit_" in cfg_name:
        return cfg_name.replace(TEXT_STREAM_MARK + "_audit_", "_audit_", 1), True
    if cfg_name.endswith(TEXT_STREAM_MARK):
        return cfg_name[: -len(TEXT_STREAM_MARK)], True
    return cfg_name, False


def check_b1_order(configs_to_run: Sequence[str], already_run: Sequence[str]) -> None:
    """A wrong arm (cache or text) draws its donors from the real CACHE arm's lengths, so that arm must run before it."""
    seen = set(already_run)
    suffix = "_audit_length_matched"
    for cfg_name in configs_to_run:
        base, _is_text = split_text_stream(cfg_name)
        if base.endswith(suffix):
            real_cache_arm = base[: -len(suffix)]
            if real_cache_arm not in seen:
                raise ValueError(f"{cfg_name} draws its donors from the real cache arm {real_cache_arm}: put it first in --configs")
        seen.add(cfg_name)


def restream_ids(tokenizer, ids: Sequence[int]) -> List[int]:
    """The ids a text relay gives the receiver for a stream: decode to text (special tokens written out), encode again."""
    text = tokenizer.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def hop_stream_ids(trace: Dict[int, dict], upto_hop: int, eos_ids: Sequence[int], stop_id: int) -> List[int]:
    """The stream the receiver of hop `upto_hop` is given: [prompt, generated tokens, stop token] of every earlier hop (D3).

    `trace[hop]` holds "prompt_ids" (the hop's own prompt, without any stream before it) and "gen_ids"."""
    stream: List[int] = []
    for hop in range(upto_hop):
        record = trace[hop]
        stream.extend(relayed_turn_ids(record["prompt_ids"], record["gen_ids"], eos_ids, stop_id))
    return stream


def within_tolerance(length: int, target: int, tolerance: float) -> bool:
    return abs(length - target) <= tolerance * target


def two_channel_eligible(entries: Sequence[dict], exclude_key: str, target_cache_len: int, target_text_len: int,
                         tolerance: float = LENGTH_MATCH_TOLERANCE) -> List[dict]:
    """Pool entries usable as a donor: not the question itself, cache length AND text length within tolerance of the targets."""
    eligible = []
    for entry in entries:
        if entry["key"] == exclude_key:
            continue
        if "text_len" not in entry:
            raise ValueError("this pool has no re-encoded text lengths (it was built without --b1); rebuild it")
        if within_tolerance(entry["len"], target_cache_len, tolerance) and \
                within_tolerance(entry["text_len"], target_text_len, tolerance):
            eligible.append(entry)
    return eligible


def donor_rng(audit_donor_seed: int, question_key: str, hop: int) -> _random_module.Random:
    """The donor draw of one question and hop: seeded by (seed, question, hop), so a skipped question never shifts another's."""
    return _random_module.Random(stable_seed("b1_donor", audit_donor_seed, question_key, hop))


def build_donor_record(pool, question_key: str, targets: Dict[int, Tuple[int, int]], audit_donor_seed: int,
                       tolerance: float = LENGTH_MATCH_TOLERANCE) -> Dict[int, dict]:
    """One donor per receiver hop. `targets[hop]` = (real cache length, real text length) of the real cache arm at that hop.

    The entry is {"order", "key", ...lengths..., "n_eligible"} or {"unavailable": reason} when no donor fits."""
    record: Dict[int, dict] = {}
    for hop, (target_cache_len, target_text_len) in sorted(targets.items()):
        entries = pool.entries(hop)
        eligible = two_channel_eligible(entries, question_key, target_cache_len, target_text_len, tolerance)
        base = {"target_cache_len": int(target_cache_len), "target_text_len": int(target_text_len),
                "pool_size": len(entries), "n_eligible": len(eligible), "tolerance": tolerance}
        if not eligible:
            record[hop] = {**base, "unavailable": "no donor within %.0f%% of the target length in both channels"
                           % (tolerance * 100)}
            continue
        chosen = donor_rng(audit_donor_seed, question_key, hop).choice(eligible)
        record[hop] = {**base, "order": int(chosen["order"]), "key": chosen["key"],
                       "donor_cache_len": int(chosen["len"]), "donor_text_len": int(chosen["text_len"]),
                       "donor_question": chosen.get("text", "")}
    return record


def first_unavailable(record: Dict[int, dict]) -> Optional[str]:
    """The reason of the first hop without a donor, or None when every hop has one."""
    for hop in sorted(record):
        if "unavailable" in record[hop]:
            return f"hop {hop}: {record[hop]['unavailable']}"
    return None


class DonorRecordStore:
    """The donor records of a run, by question key; written as b1_donors.json so the two wrong arms visibly share them."""

    def __init__(self):
        self.records: Dict[str, Dict[int, dict]] = {}

    def get_or_build(self, pool, question_key: str, targets: Dict[int, Tuple[int, int]], audit_donor_seed: int,
                     tolerance: float = LENGTH_MATCH_TOLERANCE) -> Dict[int, dict]:
        if question_key not in self.records:
            self.records[question_key] = build_donor_record(pool, question_key, targets, audit_donor_seed, tolerance)
        return self.records[question_key]

    def save(self, path: Path) -> None:
        serializable = {key: {str(hop): entry for hop, entry in record.items()} for key, record in self.records.items()}
        Path(path).write_text(json.dumps(serializable, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "DonorRecordStore":
        store = cls()
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        store.records = {key: {int(hop): entry for hop, entry in record.items()} for key, record in data.items()}
        return store


class RecordedDonorSource:
    """A donor source for the wrong CACHE arm that reads the shared donor record instead of drawing its own donor.

    Same fetch() interface as LengthMatchedSource, so apply_causal_audit's "length_matched" mode uses it unchanged."""

    def __init__(self, pool):
        self.pool = pool

    def fetch(self, agent_idx: int, question_key: str, real_kv, rng=None, pipeline=None, question=None, **_context):
        record = getattr(pipeline, "b1_donor", None)
        if record is None or agent_idx not in record:
            raise DonorUnavailable(f"no shared donor record for hop {agent_idx}")
        entry = record[agent_idx]
        if "unavailable" in entry:
            raise DonorUnavailable(entry["unavailable"], {"mode": "length_matched", "agent_idx": agent_idx, **entry})
        device = real_kv[0][0].device
        kv = self.pool.load_entry_kv(agent_idx, entry["order"], device)
        donor_len = int(kv[0][0].shape[2])
        target_len = int(real_kv[0][0].shape[2])
        return kv, {"agent_idx": agent_idx, "skipped": False, "donor_question_key": entry["key"],
                    "donor_pool_order": entry["order"], "donor_cache_len": donor_len, "target_cache_len": target_len,
                    "len_ratio": donor_len / target_len, "handling": "shared_donor_record",
                    "n_eligible": entry["n_eligible"], "pool_size": entry["pool_size"]}
