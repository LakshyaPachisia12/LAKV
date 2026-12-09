"""The delegation arms of the matrix and what each one does to the RLM+KV session (lakv/rlm_repl_kv.py).

Pure Python: no torch, no model. condition_plan.py uses it to accept a delegation arm, and harness/delegation_runner.py
to build the session for it. An arm changes only what the root gets back from a sub-call.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class DelegationArm:
    return_channel: str   # "kv": the sub-call's cache is spliced into the root's; "text": its answer is appended as text
    audit_mode: str       # RLMKVSession.causal_audit_mode
    # X4 (docs/plans/THESIS_DECISION_DEC7.md): is the cache arm's loss a value error or framing?
    splice_prefix: bool = False   # kv: splice the sub-call's WHOLE cache (its prompt, gold passages and answer), not the answer region
    text_bare: bool = False       # text: append only the answer tokens and the bare turn marker, as the kv splice frames it
    # N5a (docs/plans/EXPERIMENT_LIST_DEC7.md): splice the sub-call's prompt region (its instructions, gold passages and
    # the query) WITHOUT its answer. If this scores like real_prefix, the passages, not the answer, carry the gain.
    splice_context: bool = False
    # ACL experiment C (lakv/context_ablation.py): how much of the sub-call's context must travel with its answer?
    splice_sinks_only: bool = False   # kv: the first 8 tokens of the sub-call's cache + its answer region
    splice_top_ctx: bool = False      # kv: those 8 tokens + the 10% of prompt tokens the answer attends to most + the answer

    @property
    def needs_donor_pool(self) -> bool:
        return self.audit_mode == "length_matched"


# arm name -> audit mode. All of them use the kv channel; the text relay has only the real arm.
KV_ARMS = {
    "real": "none",
    "none": "dropped",
    "wrong": "length_matched",
    "zeroed": "zeroed",
    "random": "random",
}


# Delegation v2 has no random arm (docs/rlm_v2_plan.md).
KV_ARMS_V2 = {name: mode for name, mode in KV_ARMS.items() if name != "random"}


def delegation_arm(arm: str, relay: str, layout: str = "delegation") -> DelegationArm:
    """The session settings of one delegation arm. Raises NotImplementedError for an arm that does not exist."""
    kv_arms = KV_ARMS_V2 if layout == "delegation_v2" else KV_ARMS
    v2 = layout == "delegation_v2"
    if relay == "text":
        if v2 and arm == "real_bare":
            return DelegationArm(return_channel="text", audit_mode="none", text_bare=True)
        if arm != "real":
            raise NotImplementedError(f"delegation arm {arm!r} with relay=text: only real (and real_bare in v2) exist as text")
        return DelegationArm(return_channel="text", audit_mode="none")
    if v2 and arm == "real_prefix":
        return DelegationArm(return_channel="kv", audit_mode="none", splice_prefix=True)
    if v2 and arm == "real_context":
        return DelegationArm(return_channel="kv", audit_mode="none", splice_context=True)
    if v2 and arm == "real_sinks_only":
        return DelegationArm(return_channel="kv", audit_mode="none", splice_sinks_only=True)
    if v2 and arm == "real_top10_ctx":
        return DelegationArm(return_channel="kv", audit_mode="none", splice_top_ctx=True)
    if arm not in kv_arms:
        raise NotImplementedError(f"{layout} arm {arm!r} does not exist (have: {sorted(kv_arms)})")
    return DelegationArm(return_channel="kv", audit_mode=kv_arms[arm])
