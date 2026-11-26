"""
LAKV Module: causal audit of relayed KV cache.

Phase 1 of the research-extensions plan (lakv_research_extensions_prompt.md).
Paper: "When Does Latent Communication Pay? A Causal Audit of Relayed KV
Caches in Multi-Agent LLMs" (arXiv 2608.04893) — summarized via web search,
not read from the primary source. Treat the mechanism below as this
project's own design inspired by that idea, not a verified reproduction of
its exact method.

Answers: is a config's accuracy coming from the REAL relayed KV content, or
just from the receiving agent having SOME non-empty cache to attend over?
Substitutes the KV handed from one agent to the next with:
  - zeroed        : every K/V tensor zeroed out
  - random        : per-tensor moment-matched noise (same mean/std, no
                    real structure)
  - mismatched    : another, unrelated HELD-OUT question's real KV at the
                    same hop (same shapes as closely as possible, wrong
                    content) — see KVAuditPool below for how "held-out" is
                    enforced.

If the real config clearly beats all three substitutes, that's evidence the
relay is transmitting real reasoning content. If a substitute comes close,
that's a real, reportable finding that qualifies the "KV relay works" story
— see the research-extensions brief's Phase 1 section for how to interpret
either outcome.

2026-11-25 reassessment (docs/reassessment/): the legacy "mismatched" mode
truncates OR ZERO-PADS the donor to the real cache's length (_match_seq_len),
so roughly half of all legacy mismatched hops carried a block of zero K/V
slots next to the receiver. That mixes three perturbations: wrong content,
zero slots inside the softmax, and a position gap. Kept unchanged so every
historical run stays reproducible. Phase 1 adds modes that separate them:

  - mismatched_natural : donor's real cache at its OWN length, no resize.
                         Receiver positions then start at the donor length,
                         exactly where they would after the donor's own chain.
  - real_zero_tail     : the REAL cache plus pad_len zero K/V slots appended
                         (the legacy padded structure, minus the wrong
                         content). Receiver starts after the zeros, as in
                         legacy padding.
  - real_pos_gap       : the REAL cache, unchanged; the CALLER starts the
                         receiver gap_len positions later (no zero slots).
  - real_manual_decode : the REAL cache, unchanged; the CALLER forces the
                         manual per-token decode loop real_pos_gap needs, so
                         a code-path difference is not mistaken for a
                         position effect.

  - masked             : the REAL cache, unchanged; the CALLER masks the
                         whole relayed span in EVERY layer
                         (lakv/span_mask.py). A geometry-preserving "no
                         content" control with no zero keys in the softmax:
                         positions are as in the real condition, but nothing
                         relayed is attended to. Unlike "zeroed", it is
                         invariant to the cache's values by construction.

Every mode's log records the real length, injected length, donor identity and
length, the resize operation and pad/truncation token counts.
"""

from __future__ import annotations

import random as _random_module
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch


KVTuple = Tuple[Tuple[torch.Tensor, torch.Tensor], ...]  # per-layer (K, V)

LEGACY_AUDIT_MODES = ("none", "zeroed", "random", "mismatched")
# Phase 1 (2026-11-25) modes. In the sequential chain they act at the FINAL
# receiving hop only: the final hop's substitution replaces the whole
# cumulative cache anyway, so the answer depends only on it, and a zero tail
# at hop 1 would persist into hop 2 and compound.
PHASE1_AUDIT_MODES = ("mismatched_natural", "real_zero_tail", "real_pos_gap", "real_manual_decode",
                      "masked")
DONOR_AUDIT_MODES = ("mismatched", "mismatched_natural")
DEFAULT_PAD_LEN = 512   # ~ median legacy pad on Qwen2.5 HotpotQA chain hops
DEFAULT_GAP_LEN = 512


# ─── stateless substitutions ──────────────────────────────────────────────────

def zero_kv(real_kv: KVTuple) -> KVTuple:
    """Zero out every K/V tensor, preserving shape/dtype/device."""
    return tuple((torch.zeros_like(k), torch.zeros_like(v)) for k, v in real_kv)


def moment_matched_random_kv(real_kv: KVTuple, generator: Optional[torch.Generator] = None) -> KVTuple:
    """Replace each K/V tensor with noise matching ITS OWN per-tensor
    mean/std — not a single global mean/std shared across all layers/tensors,
    since KV magnitude varies a lot layer-to-layer and we want "same
    distribution shape, wrong content" per tensor, not a coarser single
    distribution that would itself be an unrealistic substitute.
    """
    out = []
    for k, v in real_kv:
        k_f, v_f = k.float(), v.float()
        k_mean, k_std = k_f.mean().item(), k_f.std().clamp_min(1e-6).item()
        v_mean, v_std = v_f.mean().item(), v_f.std().clamp_min(1e-6).item()
        rk = torch.normal(k_mean, k_std, size=k.shape, generator=generator,
                           device=k.device, dtype=torch.float32).to(k.dtype)
        rv = torch.normal(v_mean, v_std, size=v.shape, generator=generator,
                           device=v.device, dtype=torch.float32).to(v.dtype)
        out.append((rk, rv))
    return tuple(out)


def _match_seq_len(donor: torch.Tensor, target_shape: torch.Size, seq_dim: int = 2) -> Tuple[torch.Tensor, bool]:
    """Truncate or zero-pad donor along seq_dim to match target_shape there.

    Every other dim (batch, n_kv_heads, head_dim) comes from the same model
    and is assumed already equal — only seq_len (how many tokens the donor
    question's hop happened to produce) can legitimately differ between two
    different questions.
    """
    if donor.shape == target_shape:
        return donor, False
    donor_len = donor.shape[seq_dim]
    target_len = target_shape[seq_dim]
    if donor_len > target_len:
        idx = [slice(None)] * donor.dim()
        idx[seq_dim] = slice(0, target_len)
        return donor[tuple(idx)].contiguous(), True
    if donor_len < target_len:
        pad_shape = list(donor.shape)
        pad_shape[seq_dim] = target_len - donor_len
        pad = torch.zeros(pad_shape, dtype=donor.dtype, device=donor.device)
        return torch.cat([donor, pad], dim=seq_dim), True
    return donor, False


def resize_info(donor_len: int, target_len: int) -> dict:
    """What _match_seq_len does to a donor of donor_len for a target of
    target_len, as loggable numbers."""
    if donor_len < target_len:
        return {"resize_op": "pad", "pad_tokens": target_len - donor_len, "trunc_tokens": 0}
    if donor_len > target_len:
        return {"resize_op": "truncate", "pad_tokens": 0, "trunc_tokens": donor_len - target_len}
    return {"resize_op": "none", "pad_tokens": 0, "trunc_tokens": 0}


def append_zero_tail(real_kv: KVTuple, n: int, seq_dim: int = 2) -> KVTuple:
    """Real cache plus n zero K/V slots at the end (real_zero_tail)."""
    if n < 0:
        raise ValueError(f"zero-tail length must be >= 0, got {n}")
    if n == 0:
        return real_kv
    out = []
    for k, v in real_kv:
        ks = list(k.shape); ks[seq_dim] = n
        vs = list(v.shape); vs[seq_dim] = n
        out.append((torch.cat([k, torch.zeros(ks, dtype=k.dtype, device=k.device)], dim=seq_dim),
                    torch.cat([v, torch.zeros(vs, dtype=v.dtype, device=v.device)], dim=seq_dim)))
    return tuple(out)


def build_donor_schedule(scored_keys: List[str], donor_keys: List[str], replicate: int = 0,
                         n_replicates: int = 3, seed: int = 0) -> Dict[str, str]:
    """Deterministic, balanced donor assignment: {scored question key: donor key}.

    Item i gets donor perm[(i + replicate * step) % P], step = P // n_replicates,
    where perm is a seeded permutation of the P donors. Properties (unit-tested):
      * same item -> same donor in EVERY condition that uses donors (KV
        resized, KV natural, text), because the schedule, not run order,
        decides the donor;
      * an item's n_replicates donors are distinct;
      * within a replicate, donor use counts differ by at most 1.
    Unlike the legacy rng.choice, the draw does not depend on how many hops
    or questions ran before, so adding or removing a config cannot change
    another config's donors.
    """
    P = len(donor_keys)
    if P < n_replicates or P == 0:
        raise ValueError(f"need at least n_replicates={n_replicates} donors, got {P}")
    if not (0 <= replicate < n_replicates):
        raise ValueError(f"replicate must be in [0, {n_replicates}), got {replicate}")
    overlap = set(scored_keys) & set(donor_keys)
    if overlap:
        raise ValueError(f"{len(overlap)} scored questions are also donors; the pool must be held out")
    perm = list(range(P))
    _random_module.Random(seed).shuffle(perm)
    step = P // n_replicates
    return {k: donor_keys[perm[(i + replicate * step) % P]] for i, k in enumerate(scored_keys)}


# ─── mismatched-example pool ──────────────────────────────────────────────────

@dataclass
class _PoolEntry:
    question_key: str
    kv: KVTuple  # stored on CPU
    question_text: str = ""  # full question text, for post-hoc "did the wrong
    # answer bleed content from the DONOR question" analysis — question_key
    # alone is a hash, not reversible back to readable text.
    # Donor's own prompt length inside kv (RLM+KV child calls: the answer span
    # starts here). None where it isn't recorded or isn't needed.
    prompt_len: Optional[int] = None
    # Order in which this question first entered the pool (any agent_idx), so
    # the same held-out question has the same id at every hop.
    held_out_index: int = -1

    @property
    def seq_len(self) -> int:
        return int(self.kv[0][0].shape[2])


class KVAuditPool:
    """Holds real, per-hop relayed KV captured from a small set of HELD-OUT
    questions — questions that are never among the ones actually being
    scored in an audit run, so "mismatched" mode can never leak a question's
    own content back to itself.

    Build this via a separate pre-pass (see Evaluator._build_audit_pool in
    evaluator.py) BEFORE running any scored `mismatched` config, then treat
    it as read-only during the scored run. Keyed by agent_idx (the
    RECEIVING agent's index in the chain) since hop 1 (Verifier receiving
    from Reasoner) and hop 2 (Finalizer receiving from Verifier) draw from
    different content distributions.
    """

    def __init__(self, max_size_per_agent: int = 20):
        self.max_size_per_agent = max_size_per_agent
        self._pools: Dict[int, List[_PoolEntry]] = {}
        self._order: Dict[str, int] = {}

    def add(self, agent_idx: int, question_key: str, kv: KVTuple, question_text: str = "",
            prompt_len: Optional[int] = None) -> None:
        pool = self._pools.setdefault(agent_idx, [])
        if any(e.question_key == question_key for e in pool):
            return
        held_out_index = self._order.setdefault(question_key, len(self._order))
        # Stored on CPU so a 20-example pool across both hops doesn't sit on
        # the GPU the whole time competing with the model's own memory —
        # moved back to the target device only at sample() time.
        cpu_kv = tuple((k.detach().to("cpu"), v.detach().to("cpu")) for k, v in kv)
        pool.append(_PoolEntry(question_key, cpu_kv, question_text,
                               prompt_len=prompt_len, held_out_index=held_out_index))
        if len(pool) > self.max_size_per_agent:
            pool.pop(0)

    def size(self, agent_idx: int) -> int:
        return len(self._pools.get(agent_idx, []))

    def donor_keys(self, agent_idx: Optional[int] = None) -> List[str]:
        """Pool question keys in held-out order. With agent_idx=None, keys present
        at EVERY agent_idx (the donors usable for a whole-chain substitution)."""
        if agent_idx is not None:
            return [e.question_key for e in self._pools.get(agent_idx, [])]
        if not self._pools:
            return []
        common = set.intersection(*({e.question_key for e in p} for p in self._pools.values()))
        return sorted(common, key=lambda k: self._order[k])

    def manifest(self) -> List[dict]:
        """Loggable description of every entry (no tensors)."""
        return [{"agent_idx": a, "question_key": e.question_key, "held_out_index": e.held_out_index,
                 "seq_len": e.seq_len, "prompt_len": e.prompt_len,
                 "question": e.question_text[-300:]}
                for a, p in sorted(self._pools.items()) for e in p]

    def sample_entry(self, agent_idx: int, exclude_question_key: str,
                     rng: Optional[_random_module.Random] = None,
                     donor_key: Optional[str] = None) -> Optional[_PoolEntry]:
        """Pick a donor entry. donor_key=None: legacy rng.choice over eligible
        entries (same RNG consumption as before, so old runs reproduce).
        donor_key given (scheduled design): exactly that entry, or an error."""
        pool = self._pools.get(agent_idx, [])
        if donor_key is not None:
            if donor_key == exclude_question_key:
                raise ValueError("scheduled donor is the scored question itself")
            for e in pool:
                if e.question_key == donor_key:
                    return e
            raise KeyError(f"scheduled donor {donor_key!r} not in pool for agent_idx={agent_idx}")
        eligible = [e for e in pool if e.question_key != exclude_question_key]
        if not eligible:
            return None
        return (rng or _random_module).choice(eligible)

    def sample(
        self, agent_idx: int, exclude_question_key: str, target_shape: torch.Size,
        device, rng: Optional[_random_module.Random] = None,
    ) -> Tuple[Optional[KVTuple], bool, str]:
        """Return (substitute_kv, was_shape_resized, donor_question_text).
        substitute_kv is None only if this agent_idx's pool has no eligible
        entries at all — this should never happen if the pool was pre-built
        correctly (it means the pool wasn't populated for this agent_idx
        before the audit run started); callers should treat None as a setup
        error, not a per-sample condition to paper over silently.

        donor_question_text (empty string if substitute_kv is None) records
        WHICH held-out question's content was actually substituted in — not
        just that a substitution happened. Exists so a "mismatched" run's
        wrong answers can be checked for whether they reflect the donor
        question's topic bleeding through, rather than only measuring the
        accuracy drop — a corrupted hop silently steering the final answer
        toward unrelated content would be a materially different, more
        concerning finding than an accuracy drop alone.
        """
        entry = self.sample_entry(agent_idx, exclude_question_key, rng=rng)
        if entry is None:
            return None, False, ""
        return self.resize_entry(entry, target_shape, device)

    @staticmethod
    def resize_entry(entry: _PoolEntry, target_shape: torch.Size, device) -> Tuple[KVTuple, bool, str]:
        """Legacy construction: donor truncated or zero-padded to target_shape."""
        resized = False
        out = []
        for k, v in entry.kv:
            k_dev, v_dev = k.to(device), v.to(device)
            k_matched, k_resized = _match_seq_len(k_dev, target_shape)
            v_matched, v_resized = _match_seq_len(v_dev, target_shape)
            resized = resized or k_resized or v_resized
            out.append((k_matched, v_matched))
        return tuple(out), resized, entry.question_text


# ─── dispatch ─────────────────────────────────────────────────────────────────

def apply_causal_audit(
    mode: str,
    real_kv: KVTuple,
    agent_idx: int,
    question_key: str,
    pool: Optional[KVAuditPool] = None,
    generator: Optional[torch.Generator] = None,
    rng: Optional[_random_module.Random] = None,
    donor_key: Optional[str] = None,
    pad_len: int = DEFAULT_PAD_LEN,
    gap_len: int = DEFAULT_GAP_LEN,
) -> Tuple[KVTuple, dict]:
    """Dispatch to the right substitution for PipelineConfig.causal_audit_mode.

    Returns (kv_to_inject, audit_log). audit_log always has "mode", "real_len"
    (pre-substitution length) and "injected_len". Donor modes add donor_key,
    donor_held_out_index, donor_len, donor_prompt_len, resize_op, pad_tokens,
    trunc_tokens, donor_question. donor_key selects a scheduled donor
    (build_donor_schedule); None keeps the legacy rng draw.

    real_pos_gap / real_manual_decode return the real cache unchanged: the
    position gap and forced decode path are applied by the caller, which
    reads "position_gap" / "force_manual_decode" from the log.
    """
    real_len = int(real_kv[0][0].shape[2])
    base = {"mode": mode, "real_len": real_len}

    if mode == "none":
        return real_kv, {"mode": "none"}

    if mode == "zeroed":
        return zero_kv(real_kv), {**base, "injected_len": real_len}

    if mode == "random":
        return moment_matched_random_kv(real_kv, generator=generator), {**base, "injected_len": real_len}

    if mode == "real_zero_tail":
        return append_zero_tail(real_kv, pad_len), {
            **base, "injected_len": real_len + pad_len, "resize_op": "pad",
            "pad_tokens": pad_len, "trunc_tokens": 0}

    if mode == "real_pos_gap":
        return real_kv, {**base, "injected_len": real_len, "position_gap": gap_len,
                         "force_manual_decode": True}

    if mode == "real_manual_decode":
        return real_kv, {**base, "injected_len": real_len, "position_gap": 0,
                         "force_manual_decode": True}

    if mode == "masked":
        return real_kv, {**base, "injected_len": real_len, "mask_all_layers": True}

    if mode == "mismatched_natural":
        if pool is None:
            raise ValueError("causal_audit_mode='mismatched_natural' requires a KVAuditPool")
        entry = pool.sample_entry(agent_idx, question_key, rng=rng, donor_key=donor_key)
        if entry is None:
            raise RuntimeError(f"KVAuditPool has no eligible entries for agent_idx={agent_idx}")
        device = real_kv[0][0].device
        donor = tuple((k.to(device), v.to(device)) for k, v in entry.kv)
        return donor, {
            **base, "injected_len": entry.seq_len, "donor_key": entry.question_key,
            "donor_held_out_index": entry.held_out_index, "donor_len": entry.seq_len,
            "donor_prompt_len": entry.prompt_len,
            "resize_op": "none", "pad_tokens": 0, "trunc_tokens": 0,
            "length_diff": entry.seq_len - real_len,
            "donor_question": entry.question_text,
        }

    if mode == "mismatched":
        if pool is None:
            raise ValueError("causal_audit_mode='mismatched' requires a KVAuditPool")
        target_shape = real_kv[0][0].shape
        device = real_kv[0][0].device
        entry = pool.sample_entry(agent_idx, question_key, rng=rng, donor_key=donor_key)
        if entry is None:
            substitute = None
        else:
            substitute, was_resized, donor_question = pool.resize_entry(entry, target_shape, device)
        if substitute is None:
            # The pool for this agent_idx was never populated before this
            # audit run started — a setup bug (wrong pool passed in, or the
            # pre-pass never ran for this agent_idx), not a legitimate
            # per-sample outcome. Fail loudly rather than silently falling
            # back to zeros, which would quietly mix audit conditions inside
            # one supposedly-uniform "mismatched" run.
            raise RuntimeError(
                f"KVAuditPool has no eligible entries for agent_idx={agent_idx} "
                f"(question_key={question_key!r}) — was the pool pre-built for this "
                f"agent before running the audit config?"
            )
        return substitute, {
            **base, "injected_len": real_len,
            "shape_resized": was_resized, "donor_question": donor_question,
            "donor_key": entry.question_key, "donor_held_out_index": entry.held_out_index,
            "donor_len": entry.seq_len, "donor_prompt_len": entry.prompt_len,
            **resize_info(entry.seq_len, real_len),
        }

    raise ValueError(f"Unknown causal_audit_mode: {mode!r}")
