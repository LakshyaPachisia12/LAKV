"""Wave A (docs/reassessment/RESULTS_LOG.md R-064): prune each child's cache before the fan-in merge.

Per child the aggregator receives: the first 8 tokens, ceil(p * prompt_len) other prompt tokens (the ones the child's own
answer tokens attend to most, or a random draw of the same size as the control), and the whole answer region
(lakv/context_ablation.select_positions). Kept tokens are re-based contiguously, in their original order, and then placed
by the merge strategy exactly as full caches are:
  concat          child c starts where child c-1 ends
  right_aligned   every child ends right before the aggregator
Keys are rotated from their old position to their new one; values are untouched.

With every position kept (p = 100%) the merged cache is bit-identical to RecursiveKVPipeline.merge_child_kv: a child
whose tokens did not move relative to each other goes through the same scalar shift, in the same single rotation.
"""
import hashlib
from typing import List, Optional, Sequence

import torch

from lakv.anchor_table import AnchorTable
from lakv.context_ablation import rope_shift_k_per_token

PRUNE_MODES = ("top", "random")
PRUNE_STRATEGIES = ("concat", "right_aligned")   # the two merges R-064 registers


def random_seed(base_seed: int, q_key: str, child_idx: int, frac: float) -> int:
    """A stable seed for the random control: the same question and child draw the same tokens in every run."""
    text = f"{base_seed}|{q_key}|{child_idx}|{frac:.4f}"
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def merge_pruned_kv(child_kvs: Sequence[tuple], keeps: Sequence[Sequence[int]], theta,
                    extra_shifts: Optional[List[int]] = None) -> tuple:
    """Keep positions keeps[c] of child c, then merge. extra_shifts is merge_extra_shifts() of the PRUNED lengths
    (None: plain concatenation)."""
    if not child_kvs or len(child_kvs) != len(keeps):
        raise ValueError(f"need one list of kept positions per child, got {len(child_kvs)} children and {len(keeps)} lists")
    per_child = []
    cumulative = 0
    for c, (kv, keep) in enumerate(zip(child_kvs, keeps)):
        keep = list(keep)
        length = int(kv[0][0].shape[2])
        if not keep or keep != sorted(set(keep)) or keep[0] < 0 or keep[-1] >= length:
            raise ValueError(f"child {c}: kept positions must be sorted, unique and inside 0..{length - 1}")
        base = cumulative + (extra_shifts[c] if extra_shifts else 0)   # where this child's first kept token goes
        idx = torch.tensor(keep, dtype=torch.long, device=kv[0][0].device)
        moved = torch.arange(len(keep), device=idx.device) - idx        # movement inside the child from dropping tokens
        compacted = bool((moved != 0).any())
        layers = []
        for k, v in kv:
            k_kept, v_kept = k.index_select(2, idx), v.index_select(2, idx)
            if compacted:
                k_kept = rope_shift_k_per_token(k_kept, moved + base, theta)
            elif base != 0:
                k_kept = AnchorTable._rope_shift_k(k_kept, shift=base, theta=theta)
            layers.append((k_kept, v_kept))
        per_child.append(layers)
        cumulative += len(keep)
    return tuple((torch.cat([child[i][0] for child in per_child], dim=2),
                  torch.cat([child[i][1] for child in per_child], dim=2))
                 for i in range(len(child_kvs[0])))
