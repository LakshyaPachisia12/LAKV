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

    @property
    def needs_donor_pool(self) -> bool:
        return self.audit_mode in DONOR_MODES


# arm name -> (audit mode, which children). All of them use the kv channel.
# "length_matched" and "wrong" are the same arm here: both replace every child by a donor within 5% of its length.
# "aggregator_only" and "none" are the same arm too: every child dropped, the aggregator sees the question only.
KV_ARMS = {
    "real": ("none", "all"),
    "none": ("dropped", "all"),
    "aggregator_only": ("dropped", "all"),
    "wrong": ("length_matched", "all"),
    "length_matched": ("length_matched", "all"),
    "zeroed": ("zeroed", "all"),
    "random": ("random", "all"),
    "shift_control": ("shift_control", "all"),
    "one_child_wrong": ("length_matched", "one"),
    "one_child_none": ("dropped", "one"),
}
ONE_CHILD_ARMS = ("one_child_wrong", "one_child_none")
ALL_ARMS = tuple(KV_ARMS) + ("reverse_merge",)


def fanin_arm(arm: str, relay: str, replaced_child: int = -1) -> FaninArm:
    """The pipeline settings of one fan-in arm. Raises NotImplementedError for an arm the fan-in does not have.

    replaced_child is the child that the one_child_* arms change (-1 = the last child)."""
    if relay == "text":
        if arm != "real":
            raise NotImplementedError(f"fan-in arm {arm!r} with relay=text: only the real arm exists as text")
        return FaninArm(return_channel="text", audit_mode="none")
    if arm == "reverse_merge":
        return FaninArm(return_channel="kv", audit_mode="none", reverse_merge=True)
    if arm not in KV_ARMS:
        raise NotImplementedError(f"fan-in arm {arm!r} does not exist (have: {sorted(ALL_ARMS)})")
    audit_mode, which = KV_ARMS[arm]
    child_idx = replaced_child if which == "one" else "all"
    return FaninArm(return_channel="kv", audit_mode=audit_mode, child_idx=child_idx)
