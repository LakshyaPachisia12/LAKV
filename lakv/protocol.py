"""Protocol switches (docs/PROTOCOL_V2.md). Every switch is off by default, and with every switch off the pipeline
behaves exactly as it did before this module existed (tests/test_golden_pipeline_v1.py).

`--protocol v2` turns on the bundle V2_BUNDLE. Each switch can also be set alone (`--fix_d3`) or switched off under v2
(`--no-fix_d3`). Only switches that are implemented appear here; the bundle grows one step at a time.
"""

import argparse
from dataclasses import dataclass, fields
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class ProtocolSwitches:
    fix_d3: bool = False            # relay the sender's stop token; no second BOS when a cache precedes a prompt
    fix_d1_hop0: bool = False       # repetition penalty covers the current turn's generated tokens only, at hop 0
    fix_d1_receivers: bool = False  # the same at hops 1 and 2 (matters for arms that relay no cache, like none)
    fix_d4: bool = False            # one neutral system prompt per hop, shared by every arm
    d4_wording: str = "neutral"     # which neutral wording --fix_d4 uses: neutral (approved), b1 or b1_explicit (proposed)
    fix_d2: bool = False            # the none_filler arms exist: same-length neutral filler in place of the cache
    fix_d11: bool = False           # the random arm's noise is seeded per question and hop
    b1: bool = False                # B1 step 1: text-stream arms (A_nopass_text...), donor ids in the pool, a shared donor record
    report_d9: bool = False         # write d9_report.json: wrong-arm skips, length ratios, real vs none on both sets
    fix_d7: bool = False            # the text relay: the kv arms' penalty, budget and penalty scope; D3's stop-token rule
    fix_d10: bool = False           # RLM kv channels: llm_query returns a placeholder, not the child's text
    rlm_cue: str = "legacy"         # D5, RLM only: the sentence after a kv splice: legacy, none or neutral

    def enabled(self) -> List[str]:
        """The switches that differ from their default (off for a boolean, "legacy" for rlm_cue)."""
        return [f.name for f in fields(self) if getattr(self, f.name) != f.default]

    def as_dict(self) -> Dict[str, bool]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


V2_BUNDLE: Dict[str, bool] = {"fix_d3": True, "fix_d1_hop0": True, "fix_d1_receivers": True, "fix_d4": True,
                             "fix_d2": True, "fix_d11": True,
                             "report_d9": True, "fix_d7": True, "fix_d10": True, "rlm_cue": "none"}


RLM_CUE_CHOICES = ("legacy", "none", "neutral")
D4_WORDING_CHOICES = ("neutral", "b1", "b1_explicit")


def switch_names() -> List[str]:
    return [f.name for f in fields(ProtocolSwitches)]


def resolve_switches(protocol: str, overrides: Dict[str, Optional[bool]]) -> ProtocolSwitches:
    """The bundle of `protocol` ('v1' = nothing, 'v2' = V2_BUNDLE), then explicit per-switch overrides on top."""
    if protocol not in ("v1", "v2"):
        raise ValueError(f"unknown protocol {protocol!r}")
    values: Dict[str, bool] = dict(V2_BUNDLE) if protocol == "v2" else {}
    for name, value in overrides.items():
        if name not in switch_names():
            raise ValueError(f"unknown switch {name!r}")
        if value is not None:
            values[name] = value
    if values.get("rlm_cue", "legacy") not in RLM_CUE_CHOICES:
        raise ValueError(f"rlm_cue must be one of {RLM_CUE_CHOICES}, got {values['rlm_cue']!r}")
    if values.get("d4_wording", "neutral") not in D4_WORDING_CHOICES:
        raise ValueError(f"d4_wording must be one of {D4_WORDING_CHOICES}, got {values['d4_wording']!r}")
    return ProtocolSwitches(**values)


def describe_switches(switches: ProtocolSwitches) -> str:
    """One line for the start of a run: which switches are on (or that all are off, i.e. protocol v1)."""
    enabled = switches.enabled()
    if not enabled:
        return "protocol switches: none on (v1 behaviour)"
    shown = [name if isinstance(getattr(switches, name), bool) else f"{name}={getattr(switches, name)}"
             for name in enabled]
    return "protocol switches on: " + ", ".join(shown)


def add_protocol_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--protocol", choices=["v1", "v2"], default="v1",
                        help="v1 (default): every protocol switch off, behaviour unchanged. v2: the bundle of "
                             "docs/PROTOCOL_V2.md (only the switches implemented so far).")
    parser.add_argument("--fix_d3", action=argparse.BooleanOptionalAction, default=None,
                        help="D3: relay the sender's turn with its stop token (also for capped hops, one extra forward "
                             "pass); no second BOS in a prompt that follows a cache.")
    parser.add_argument("--fix_d1_hop0", action=argparse.BooleanOptionalAction, default=None,
                        help="D1, hop 0: the repetition penalty covers the current turn's generated tokens only "
                             "(the legacy scope also covered the prompt).")
    parser.add_argument("--fix_d1_receivers", "--fix_d1_receiver", dest="fix_d1_receivers",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="D1, hops 1 and 2: the same scope for a receiver that has no cache (the none arm).")
    parser.add_argument("--fix_d4", action=argparse.BooleanOptionalAction, default=None,
                        help="D4: the neutral system prompts (PROMPT_SETS['<dataset>_neutral']) for every arm.")
    parser.add_argument("--fix_d11", action=argparse.BooleanOptionalAction, default=None,
                        help="D11: seed the random arm's noise per (audit seed, question, hop), so a rerun gives the "
                             "same noise.")
    parser.add_argument("--report_d9", action=argparse.BooleanOptionalAction, default=None,
                        help="D9 (output only): write d9_report.json - for each length-matched arm the skipped "
                             "questions, the donor/real length ratios, and real vs none on the full set and on the "
                             "matched subset.")
    parser.add_argument("--fix_d7", action=argparse.BooleanOptionalAction, default=None,
                        help="D7: the text_agent relay gets the kv arms' repetition penalty and 512-token budget, the "
                             "penalty scope of D1 (generated tokens of the current turn only: receivers always, hop 0 "
                             "with --fix_d1_hop0) and, with --fix_d3, the stop-token rule of D3 (every relayed turn is "
                             "followed by its stop token; capped turns are counted).")
    parser.add_argument("--fix_d10", action=argparse.BooleanOptionalAction, default=None,
                        help="D10 (RLM scripts only): in the kv channels llm_query returns a fixed placeholder instead of "
                             "the child's decoded text, so the root's code cannot hand the child's text to final_answer "
                             "in the zeroed or random arm. The text channel is unchanged.")
    parser.add_argument("--b1", action=argparse.BooleanOptionalAction, default=None,
                        help="B1 (logs/B1_DESIGN.md), step 1: allow the text-stream arms (A_nopass_text, "
                             "A_nopass_text_audit_length_matched), store each donor stream's token ids in the pool, and draw "
                             "the wrong arms' donors once, from the real cache arm's lengths in both channels, into a shared "
                             "donor record (b1_donors.json). Needs --fix_d3. Not in the v2 bundle.")
    parser.add_argument("--d4_wording", choices=list(D4_WORDING_CHOICES), default=None,
                        help="Which neutral wording --fix_d4 puts on the receivers: neutral (the approved set, default), "
                             "b1 (drops 'on this question', so no arm is told its earlier context is about this question) "
                             "or b1_explicit (says it openly as a possibility). b1 and b1_explicit are proposals, not "
                             "the default; compare arms only within one wording.")
    parser.add_argument("--rlm_cue", choices=list(RLM_CUE_CHOICES), default=None,
                        help="D5 (RLM scripts only): the sentence appended after a kv splice. legacy (default): 'A "
                             "sub-call's answer was just added to your context above. If you now have enough "
                             "information ...'; none: nothing; neutral: 'If you now have enough information to "
                             "answer the question, call final_answer(...) instead of checking more passages.' (true "
                             "in every arm). --protocol v2 means none. The text channel never gets a cue.")
    parser.add_argument("--fix_d2", action=argparse.BooleanOptionalAction, default=None,
                        help="D2: allow the none_filler arms (configs <real arm>_audit_filler_a / _filler_b): a cache "
                             "of neutral filler tokens as long as the real arm's cache for that question and hop. "
                             "The real arm must come first in --configs.")


def switches_from_args(args: argparse.Namespace) -> ProtocolSwitches:
    overrides = {name: getattr(args, name, None) for name in switch_names()}
    return resolve_switches(getattr(args, "protocol", "v1"), overrides)


# ── token sequences of a relayed turn (D3) ──────────────────────────────────


def relay_tail(gen_ids: Sequence[int], eos_ids: Sequence[int], stop_id: int) -> Tuple[List[int], bool]:
    """Tokens that must still be fed through the model after a sender's generation returns, and whether it was capped.

    The old pipeline never feeds the last sampled token back. D3 does, so the relayed turn ends with a stop token:
    - the turn ended on a stop token: that token is the tail;
    - the turn hit the token cap (last token is content): the last token and then `stop_id` are the tail;
    - the very first sampled token was the stop token (no generated ids were kept): `stop_id` is the tail.
    """
    if len(gen_ids) == 0:
        return [stop_id], False
    last = gen_ids[-1]
    if last in set(eos_ids):
        return [last], False
    return [last, stop_id], True


def relayed_turn_ids(prompt_ids: Sequence[int], gen_ids: Sequence[int], eos_ids: Sequence[int],
                     stop_id: int) -> List[int]:
    """The token ids a sender's turn stands for in a D3 relay: prompt, generated tokens, stop token."""
    tail, _capped = relay_tail(gen_ids, eos_ids, stop_id)
    already_fed = list(gen_ids[:-1]) if len(gen_ids) > 0 else []
    return list(prompt_ids) + already_fed + tail


def strip_leading_bos(ids: Sequence[int], bos_id: Optional[int]) -> List[int]:
    """`ids` without a leading BOS token (unchanged if the tokenizer has no BOS or ids do not start with it)."""
    ids = list(ids)
    if bos_id is not None and len(ids) > 0 and ids[0] == bos_id:
        return ids[1:]
    return ids
