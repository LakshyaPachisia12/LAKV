"""The fan-in arms of the matrix (B5, logs/B5_DESIGN.md) and what each one does to the fan-in pipeline.

Pure Python: no torch, no model. condition_plan.py uses it to accept a fan-in arm, and harness/fanin_runner.py to build
the pipeline config for it.

The fan-in has two children (children 0 and 1) and one aggregator. An arm changes only what reaches the aggregator.
"""

from dataclasses import dataclass
from typing import Union

# Arms that substitute a donor child cache, so they need the donor pool.
DONOR_MODES = ("length_matched", "shift_control")


@dataclass(frozen=True)
class FaninArm:
    return_channel: str                 # "kv": the children's caches are merged; "text": their texts are written out
    audit_mode: str                     # RecursivePipelineConfig.causal_audit_mode
    child_idx: Union[int, str] = "all"  # which children the audit touches: "all", or one index (-1 is the last child)
    reverse_merge: bool = False         # merge the children's caches in reverse order
    token_stream: bool = False          # no cache: the aggregator gets the children's whole streams as input ids

    @property
    def needs_donor_pool(self) -> bool:
        return self.audit_mode in DONOR_MODES


# arm name -> (audit mode, which children: "all" or one child index). All of them use the kv channel.
# Matrix names that are not here on purpose: "aggregator_only" is "none" (every child dropped), and "length_matched" is "wrong"
# (every child replaced by a donor within 5%).
KV_ARMS = {
    "real": ("none", "all"),
    "none": ("dropped", "all"),
    "wrong": ("length_matched", "all"),
    "zeroed": ("zeroed", "all"),
    "random": ("random", "all"),
    "shift_control": ("shift_control", "all"),
    "one_child_wrong_c0": ("length_matched", 0),
    "one_child_wrong_c1": ("length_matched", 1),
    "one_child_none_c0": ("dropped", 0),
    "one_child_none_c1": ("dropped", 1),
}
# "fanin_text_ids" (diagnostic): the aggregator gets the SAME token stream the merged cache would hold (child 0's prompt and
# output, child 1's, then its own prompt) as ordinary input ids. It reuses the children that the real arm of the same cell
# logged (harness/fanin_runner.py::load_saved_children), so the real arm must run first.
ALL_ARMS = tuple(KV_ARMS) + ("reverse_merge", "fanin_text_ids")


def fanin_arm(arm: str, relay: str) -> FaninArm:
    """The pipeline settings of one fan-in arm. Raises NotImplementedError for an arm the fan-in does not have."""
    if relay == "text":
        if arm != "real":
            raise NotImplementedError(f"fan-in arm {arm!r} with relay=text: only the real arm exists as text")
        return FaninArm(return_channel="text", audit_mode="none")
    if arm == "fanin_text_ids":
        return FaninArm(return_channel="kv", audit_mode="none", token_stream=True)
    if arm == "reverse_merge":
        return FaninArm(return_channel="kv", audit_mode="none", reverse_merge=True)
    if arm not in KV_ARMS:
        raise NotImplementedError(f"fan-in arm {arm!r} does not exist (have: {sorted(ALL_ARMS)})")
    audit_mode, child_idx = KV_ARMS[arm]
    return FaninArm(return_channel="kv", audit_mode=audit_mode, child_idx=child_idx)
