"""The delegation arms of the matrix and what each one does to the RLM+KV session (lakv/rlm_repl_kv.py).

Pure Python: no torch, no model. condition_plan.py uses it to accept a delegation arm, and harness/delegation_runner.py
to build the session for it. An arm changes only what the root gets back from a sub-call.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class DelegationArm:
    return_channel: str   # "kv": the sub-call's cache is spliced into the root's; "text": its answer is appended as text
    audit_mode: str       # RLMKVSession.causal_audit_mode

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


def delegation_arm(arm: str, relay: str) -> DelegationArm:
    """The session settings of one delegation arm. Raises NotImplementedError for an arm that does not exist."""
    if relay == "text":
        if arm != "real":
            raise NotImplementedError(f"delegation arm {arm!r} with relay=text: only the real arm exists as text")
        return DelegationArm(return_channel="text", audit_mode="none")
    if arm not in KV_ARMS:
        raise NotImplementedError(f"delegation arm {arm!r} does not exist (have: {sorted(KV_ARMS)})")
    return DelegationArm(return_channel="kv", audit_mode=KV_ARMS[arm])
