"""The fan-in arms of the matrix (B5, logs/B5_DESIGN.md) and what each one does to the fan-in pipeline.

Pure Python: no torch, no model. condition_plan.py uses it to accept a fan-in arm, and harness/fanin_runner.py to build
the pipeline config for it.

The fan-in has two children (children 0 and 1) and one aggregator. An arm changes only what reaches the aggregator.
"""

from dataclasses import dataclass
from typing import Optional, Union

# Arms that substitute a donor child cache, so they need the donor pool.
DONOR_MODES = ("length_matched", "shift_control")


@dataclass(frozen=True)
class FaninArm:
    return_channel: str                 # "kv": the children's caches are merged; "text": their texts are written out
    audit_mode: str                     # RecursivePipelineConfig.causal_audit_mode
    child_idx: Union[int, str] = "all"  # which children the audit touches: "all", or one index (-1 is the last child)
    reverse_merge: bool = False         # merge the children's caches in reverse order
    token_stream: bool = False          # no cache: the aggregator gets the children's whole streams as input ids
    merge: Optional[str] = None         # paper 2: a MERGE_STRATEGIES name, applied to the real arm's saved children
    merge_bias: float = 0.0             # block_bias only: the bias on every child block but the last
    reverse_children: bool = False      # merge arms: put the saved children in the order (c_K-1, ..., c0) before merging
    prune: Optional[str] = None         # Wave A: "top" or "random", cut every child's cache before the merge
    prune_frac: float = 0.0             # Wave A: the share of each child's prompt tokens kept beside the first 8

    @property
    def uses_saved_children(self) -> bool:
        """The arm reuses the children the real arm of the same cell logged (so the real arm must run first)."""
        return self.token_stream or self.merge is not None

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
# Paper 2 merge arms (docs/paper2/FRAMEWORK.md; lakv/recursive_pipeline.py MERGE_STRATEGIES). Like fanin_text_ids they
# reuse the real arm's logged children, rebuilt by exact replay, so only the merge differs from the real arm.
# merge_concat is the correctness gate: it must give the real arm's answer on every question.
MERGE_ARMS = {
    "merge_concat": ("concat", 0.0),
    "merge_right_aligned": ("right_aligned", 0.0),
    "merge_reencode": ("reencode", 0.0),
    "merge_reencode_evidence": ("reencode_evidence", 0.0),
    "merge_bias_b1": ("block_bias", 1.0),
    "merge_bias_b2": ("block_bias", 2.0),
    "merge_bias_b4": ("block_bias", 4.0),
    # X3 (docs/plans/THESIS_DECISION_DEC7.md): shared start vs shared end, and distance with no competition.
    # For right_gap the second value is the gap in tokens, not a bias.
    "merge_left_aligned": ("left_aligned", 0.0),
    "merge_right_gap500": ("right_gap", 500.0),
    "merge_right_gap1000": ("right_gap", 1000.0),
}
# ACL order-invariance arms (docs/reassessment/RESULTS_LOG.md, R-037): the same saved children, merged in the reverse order.
# merge_concat_rev puts child 1 first and child 0 after it; merge_right_aligned_rev gives every child the same positions as
# merge_right_aligned, only the slot order of the keys differs (attention does not depend on slot order).
MERGE_REV_ARMS = {
    "merge_concat_rev": ("concat", 0.0),
    "merge_right_aligned_rev": ("right_aligned", 0.0),
}
# Wave A (docs/reassessment/RESULTS_LOG.md R-064; lakv/fanin_prune.py): arm -> (merge strategy, prune mode, percent).
# The 100 percent arms keep every token and exist only for the smoke gate: they must give the full merge's output.
PRUNE_PERCENTS = (10, 20, 30)
PRUNE_ARMS = {}
for _p in PRUNE_PERCENTS + (100,):
    for _strategy in ("concat", "right_aligned"):
        PRUNE_ARMS[f"merge_pruned{_p}_{_strategy}"] = (_strategy, "top", _p)
for _p in PRUNE_PERCENTS:
    PRUNE_ARMS[f"merge_random{_p}_right_aligned"] = ("right_aligned", "random", _p)
ALL_ARMS = (tuple(KV_ARMS) + ("reverse_merge", "fanin_text_ids") + tuple(MERGE_ARMS) + tuple(MERGE_REV_ARMS)
            + tuple(PRUNE_ARMS))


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
    if arm in MERGE_ARMS:
        strategy, bias = MERGE_ARMS[arm]
        return FaninArm(return_channel="kv", audit_mode="none", merge=strategy, merge_bias=bias)
    if arm in MERGE_REV_ARMS:
        strategy, bias = MERGE_REV_ARMS[arm]
        return FaninArm(return_channel="kv", audit_mode="none", merge=strategy, merge_bias=bias, reverse_children=True)
    if arm in PRUNE_ARMS:
        strategy, mode, percent = PRUNE_ARMS[arm]
        return FaninArm(return_channel="kv", audit_mode="none", merge=strategy, prune=mode, prune_frac=percent / 100)
    if arm not in KV_ARMS:
        raise NotImplementedError(f"fan-in arm {arm!r} does not exist (have: {sorted(ALL_ARMS)})")
    audit_mode, child_idx = KV_ARMS[arm]
    return FaninArm(return_channel="kv", audit_mode=audit_mode, child_idx=child_idx)
