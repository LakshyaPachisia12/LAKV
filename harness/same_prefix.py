"""Helpers for scripts/a1_same_prefix_logits.py (tested in tests/test_same_prefix.py).

Rule 8 of docs/A1_FOLLOWUP_RULES.md compares next-token logits at the first divergence step,
computed three ways on the identical prefix:
  (a) text arm, incremental decode as generated;
  (b) text arm, one full forward pass over the prefix;
  (c) cache arm, one full forward pass from the relayed cache.
A fourth, (d) cache arm incremental decode as generated, is printed as extra context only.

Operationalization of rule 8 (fixed here, before any run):
  - Two logit reports DIFFER if their argmax tokens differ, or if their top-1 minus top-2 gaps differ
    by more than 2 logits.
  - If (a) and (b) differ: "decode_vs_prefill".
  - Else, if (c) differs from (b): "relay_changes_distribution". ((b) is the reference because (b) and (c)
    are both single full forward passes and differ only in cache vs text. (c) vs (a) is also reported.)
  - Else: "neither_clause_met".
"""

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from harness.a1_checks import cache_token_stream, first_divergence, generated_tokens_in_cache
from harness.a1_divergence import first_divergent_hop

GAP_THRESHOLD_LOGITS = 2.0   # rule 8
TOP_K = 5


class ArgmaxStepSpy:
    """Wraps model.forward; keeps, per call, the argmax of the last position and its top-k.

    The argmax is taken with torch.argmax on the float32 view of the logits, which is the
    same selection greedy decoding makes (HF casts the logits to float32 before argmax; the pipeline's
    own first-token step takes argmax of the same values). exact_tie is True when the top-2 values
    are equal, i.e. when the choice between them is decided by index order, not by the model.
    Same interface as harness.a1_divergence.StepLogitSpy: install, uninstall, start, stop, steps.
    """

    def __init__(self, model, top_k: int = TOP_K):
        self.model = model
        self.top_k = top_k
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
            top = torch.topk(last, self.top_k)
            values = [float(v) for v in top.values]
            self.steps[self.label].append({
                "argmax_id": int(torch.argmax(last)),
                "top_ids": [int(i) for i in top.indices],
                "top_values": values,
                "exact_tie": values[0] == values[1],
            })
        return out


def argmax_ids(steps: Sequence[dict]) -> List[int]:
    """The greedy choices, step by step."""
    return [step["argmax_id"] for step in steps]


def build_report(top_ids: Sequence[int], top_values: Sequence[float], argmax_id: int,
                 decode: Callable[[List[int]], str]) -> Dict[str, object]:
    """A logit report: top-k with decoded tokens, the argmax id and the top-1 minus top-2 gap."""
    top = []
    for token_id, value in zip(top_ids, top_values):
        top.append({"id": int(token_id), "token": decode([int(token_id)]), "logit": float(value)})
    return {"top": top, "argmax_id": int(argmax_id), "gap": float(top_values[0] - top_values[1]),
            "exact_tie": float(top_values[0]) == float(top_values[1])}


def report_from_step(step: Optional[dict], decode: Callable[[List[int]], str]) -> Optional[Dict[str, object]]:
    if step is None:
        return None
    return build_report(step["top_ids"], step["top_values"], step["argmax_id"], decode)


def report_from_logits(logits_row: torch.Tensor, decode: Callable[[List[int]], str], k: int = TOP_K) -> Dict[str, object]:
    """Report for one [vocab] logit row (e.g. the last row of a full forward pass)."""
    row = logits_row.float()
    top = torch.topk(row, k)
    return build_report(top.indices.tolist(), top.values.tolist(), int(torch.argmax(row)), decode)


def reports_differ(first: Optional[dict], second: Optional[dict],
                   threshold: float = GAP_THRESHOLD_LOGITS) -> Dict[str, object]:
    """Whether two reports differ in the argmax token or by more than `threshold` in the gap."""
    if first is None or second is None:
        return {"comparable": False, "top1_differs": None, "gap_difference": None, "differs": None}
    top1_differs = first["argmax_id"] != second["argmax_id"]
    gap_difference = abs(first["gap"] - second["gap"])
    return {"comparable": True, "top1_differs": top1_differs, "gap_difference": gap_difference,
            "differs": bool(top1_differs or gap_difference > threshold)}


def rule8_verdict(report_a: Optional[dict], report_b: Optional[dict], report_c: Optional[dict],
                  threshold: float = GAP_THRESHOLD_LOGITS) -> Dict[str, object]:
    """Rule 8 for one question; see the module docstring for the exact operationalization."""
    a_vs_b = reports_differ(report_a, report_b, threshold)
    c_vs_b = reports_differ(report_c, report_b, threshold)
    c_vs_a = reports_differ(report_c, report_a, threshold)
    if not a_vs_b["comparable"]:
        verdict = "not_comparable"
    elif a_vs_b["differs"]:
        verdict = "decode_vs_prefill"
    elif not c_vs_b["comparable"]:
        verdict = "not_comparable"
    elif c_vs_b["differs"]:
        verdict = "relay_changes_distribution"
    else:
        verdict = "neither_clause_met"
    return {"verdict": verdict, "a_vs_b": a_vs_b, "c_vs_b": c_vs_b, "c_vs_a": c_vs_a, "threshold": threshold}


def format_report(label: str, report: Optional[dict]) -> str:
    """One printable line: the label, the gap, and the top-k tokens with logits."""
    if report is None:
        return f"  {label}: not available"
    pieces = []
    for item in report["top"]:
        pieces.append(f"{item['token']!r} {item['logit']:.3f}")
    tie = " EXACT TIE" if report["exact_tie"] else ""
    return f"  {label}: gap {report['gap']:.3f}{tie} | " + ", ".join(pieces)


# ── token identity (rule 7) ─────────────────────────────────────────────────


def streams_comparison(cache_stream: Sequence[int], text_stream: Sequence[int],
                       injected_len: Optional[int]) -> Dict[str, object]:
    """Token-id comparison of what the cache arm's relayed cache stands for and what the text arm is given."""
    mismatch = first_divergence(cache_stream, text_stream)
    return {"len_cache_stream": len(cache_stream), "len_text_stream": len(text_stream),
            "identical": mismatch is None, "first_mismatch": mismatch,
            "relayed_cache_len": injected_len,
            "cache_len_matches_stream": injected_len == len(cache_stream)}


def receiver_stream_checks(cache_hops: Sequence[dict], text_hops: Sequence[dict],
                           cache_ids_by_hop: Sequence[Sequence[int]],
                           text_ids_by_hop: Sequence[Sequence[int]]) -> List[dict]:
    """Rule 7 for every receiver hop (1 and up).

    upstream_identical says whether the two arms generated the same ids in every earlier hop. If not,
    the streams differ for a legitimate reason and the comparison is informative only.
    """
    checks = []
    for hop in range(1, len(text_hops)):
        cache_stream = cache_token_stream(cache_hops, hop)
        text_stream = cache_token_stream(text_hops, hop)
        injected = cache_hops[hop].get("injected_len")
        divergence_hop, _index = first_divergent_hop(list(cache_ids_by_hop[:hop]), list(text_ids_by_hop[:hop]))
        entry = streams_comparison(cache_stream, text_stream, injected)
        entry["hop"] = hop
        entry["upstream_identical"] = divergence_hop is None
        checks.append(entry)
    return checks


# ── the text arm and the prefix ─────────────────────────────────────────────


def run_text_arm(pipe, spy, question: str) -> List[dict]:
    """Free-running text arm (same as scripts/a1_cache_equals_text.py::run_text_chain), with step recording.

    Each hop gets the earlier turns as token ids. spy.start/stop label the steps text_hop<k>.
    """
    hops: List[dict] = []
    last_agent = pipe.config.n_agents - 1
    for agent_idx in range(pipe.config.n_agents):
        prompt_ids = pipe._agent_input_ids(question, agent_idx)[0].tolist()
        stream = cache_token_stream(hops, agent_idx)
        if agent_idx == last_agent:
            budget = pipe.config.final_max_new_tokens
        else:
            budget = pipe.config.intermediate_max_new_tokens
        ids = torch.tensor([stream + prompt_ids], device=pipe.device)
        spy.start(f"text_hop{agent_idx}")
        with torch.no_grad():
            out = pipe.model.generate(input_ids=ids, max_new_tokens=budget, **pipe.config.generation_kwargs)
        spy.stop()
        gen_ids = out[0, ids.shape[1]:].tolist()
        hops.append({"prompt_ids": prompt_ids, "gen_ids": gen_ids,
                     "n_gen_in_cache": generated_tokens_in_cache(gen_ids)})
    return hops


def prefix_parts(text_hops: Sequence[dict], hop: int, index: int) -> Dict[str, List[int]]:
    """Token ids of the prefix at generated index `index` of hop `hop`: stream + prompt + generated[:index]."""
    return {"stream": cache_token_stream(text_hops, hop),
            "prompt": list(text_hops[hop]["prompt_ids"]),
            "generated": list(text_hops[hop]["gen_ids"][:index])}


def last_row_full_forward(model, token_ids: Sequence[int], device) -> torch.Tensor:
    """Next-token logits after one full forward pass over token_ids (no cache given)."""
    ids = torch.tensor([list(token_ids)], device=device)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False, logits_to_keep=1)
    return out.logits[0, -1, :]


def expected_divergence(saved_row: dict, token_ids_of: Callable[[str], List[int]]) -> Tuple[Optional[int], Optional[int]]:
    """First (hop, index) where the two arms' SAVED hop texts differ, re-tokenized (approximate).

    Looks at hops 1 and up (hop 0 has no relayed cache). Used by the dry run only.
    """
    cache_outputs = saved_row["cache_arm"]["hop_outputs"]
    text_outputs = saved_row["text_arm"]["hop_outputs"]
    for hop in range(1, len(cache_outputs)):
        cache_ids = token_ids_of(cache_outputs[hop])
        text_ids = token_ids_of(text_outputs[hop])
        mismatch = first_divergence(cache_ids, text_ids)
        if mismatch is not None:
            return hop, mismatch
    return None, None
