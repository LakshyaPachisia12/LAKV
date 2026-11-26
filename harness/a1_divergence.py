"""Helpers for scripts/a1_divergence_margins.py and scripts/a1_noise_floor.py.

Tested in tests/test_a1_divergence.py with fake models; nothing here loads weights.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import torch


class StepLogitSpy:
    """Wraps model.forward and keeps the top-2 of the LAST position's logits per call.

    During greedy decoding every forward call produces the logits that choose the
    next token: the prefill call chooses generated token 0, each later call chooses
    the next one. So, per hop, the k-th recorded step belongs to generated token k.
    Only the top-2 ids and values are kept (cheap).
    """

    def __init__(self, model):
        self.model = model
        self.original_forward = model.forward
        self.steps: Dict[str, List[dict]] = {}
        self.label: Optional[str] = None

    def install(self):
        self.model.forward = self._spy

    def uninstall(self):
        self.model.forward = self.original_forward

    def start(self, label: str):
        self.label = label
        self.steps[label] = []

    def stop(self):
        self.label = None

    def _spy(self, *args, **kwargs):
        out = self.original_forward(*args, **kwargs)
        if self.label is not None:
            last = out.logits[0, -1, :].float()
            top = torch.topk(last, 2)
            self.steps[self.label].append({
                "top1_id": int(top.indices[0]), "top2_id": int(top.indices[1]),
                "top1": float(top.values[0]), "top2": float(top.values[1]),
            })
        return out


def step_margin(step: dict) -> float:
    """Top-1 minus top-2 logit at one decoding step."""
    return step["top1"] - step["top2"]


def chosen_ids(steps: Sequence[dict]) -> List[int]:
    """Greedy choices at each step (valid when no logits processor changes the argmax)."""
    ids = []
    for step in steps:
        ids.append(step["top1_id"])
    return ids


def first_divergent_hop(ids_a: Sequence[Sequence[int]], ids_b: Sequence[Sequence[int]]) -> Tuple[Optional[int], Optional[int]]:
    """(hop, generated-token index) of the first difference between two arms, or (None, None)."""
    for hop, (a, b) in enumerate(zip(ids_a, ids_b)):
        n = min(len(a), len(b))
        for i in range(n):
            if a[i] != b[i]:
                return hop, i
        if len(a) != len(b):
            return hop, n
    return None, None


def divergence_report(hop: Optional[int], index: Optional[int],
                      steps_a: Sequence[Sequence[dict]], steps_b: Sequence[Sequence[dict]]) -> dict:
    """Margins of both arms at the first divergent step (None where an arm has no such step)."""
    report = {"hop": hop, "index": index}
    if hop is None:
        return report
    for name, steps in (("cache", steps_a), ("text", steps_b)):
        hop_steps = steps[hop]
        if index < len(hop_steps):
            step = hop_steps[index]
            report[f"{name}_margin"] = step_margin(step)
            report[f"{name}_top1_id"] = step["top1_id"]
            report[f"{name}_top2_id"] = step["top2_id"]
        else:
            report[f"{name}_margin"] = None
    return report


def top_position_diffs(cache_logits: torch.Tensor, text_logits: torch.Tensor, token_ids: Sequence[int],
                       idx: int, hop: int, k: int) -> List[dict]:
    """The k positions with the largest max |logit difference| in one receiver hop.

    Position p is the index in the receiver's own sequence (prompt + output), which is
    also its distance from the splice boundary (p = 0 is the first token after the
    relayed cache). The logits at p predict token p + 1; next_token_prob is the text
    arm's probability for that actual next token (None at the last position).
    """
    diff = (cache_logits.float() - text_logits.float()).abs().max(dim=-1).values
    k = min(k, int(diff.shape[0]))
    top = torch.topk(diff, k)
    text_probs = torch.softmax(text_logits.float(), dim=-1)
    out = []
    for value, position in zip(top.values.tolist(), top.indices.tolist()):
        item = {"idx": idx, "hop": hop, "position": position, "distance_from_splice": position,
                "max_abs_diff": value, "input_token_id": int(token_ids[position]),
                "next_token_id": None, "next_token_prob_text": None}
        if position + 1 < len(token_ids):
            next_id = int(token_ids[position + 1])
            item["next_token_id"] = next_id
            item["next_token_prob_text"] = float(text_probs[position, next_id])
        out.append(item)
    return out


def keep_largest(items: Sequence[dict], k: int) -> List[dict]:
    ordered = sorted(items, key=lambda item: item["max_abs_diff"], reverse=True)
    return ordered[:k]


def agreement_counts(answers_a: Dict[int, str], answers_b: Dict[int, str]) -> Dict[str, int]:
    """How many shared questions have equal values in both dicts."""
    shared = sorted(set(answers_a) & set(answers_b))
    same = 0
    for idx in shared:
        if answers_a[idx] == answers_b[idx]:
            same += 1
    return {"n": len(shared), "same": same}
