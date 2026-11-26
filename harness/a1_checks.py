"""Small, model-free helpers for gate A1 (cache = text).

Gate A1 asks one question: when agent k receives the KV cache of the
earlier agents, does it compute the same thing as when it receives the
same tokens as plain text? Every function here does one comparison and is
unit-tested on CPU in tests/test_a1_checks.py.

Vocabulary used below:
  hop record  one agent's turn: the prompt token ids it was given, the token
              ids it generated, and how many of those generated tokens ended
              up inside the cache it passed on.
  stream      the flat list of token ids that a relayed cache stands for.
"""

from typing import Dict, List, Optional, Sequence

import torch


def cache_token_stream(hop_records: Sequence[dict], upto_hop: int) -> List[int]:
    """Token ids represented by the cache that agent `upto_hop` receives.

    The cache handed to agent k holds, for every earlier agent j < k, its
    prompt followed by the generated tokens that were fed back through the
    model (`n_gen_in_cache` of them). The last sampled token of a turn is
    never fed back, so it is not part of the cache.
    """
    stream: List[int] = []
    for hop_idx in range(upto_hop):
        record = hop_records[hop_idx]
        n_gen = record["n_gen_in_cache"]
        stream.extend(record["prompt_ids"])
        stream.extend(record["gen_ids"][:n_gen])
    return stream


def generated_tokens_in_cache(gen_ids: Sequence[int]) -> int:
    """How many generated tokens a turn leaves in its output cache.

    Both decode paths in lakv/pipeline.py feed every sampled token back
    through the model except the last one (an EOS, or the token that hit
    the length cap). So the cache holds all but the last generated token.
    """
    if len(gen_ids) == 0:
        return 0
    return len(gen_ids) - 1


def check_forward_call(call: dict) -> List[str]:
    """Problems with one recorded model forward call; empty list = fine.

    `call` has:
      past_len      tokens already in the cache before this call
      input_len     new tokens in this call
      pos_start     first position id used (None if the model derived it)
      pos_end       last position id used (None if the model derived it)
      mask_len      attention-mask length (None if no mask was passed)
      mask_zeros    number of zero entries in the mask (None if no mask)

    Continuity means: the new tokens sit at positions past_len ..
    past_len + input_len - 1, and the mask covers cache + new tokens with
    no hidden positions.
    """
    problems: List[str] = []
    past_len = call["past_len"]
    input_len = call["input_len"]

    if call["pos_start"] is not None:
        if call["pos_start"] != past_len:
            problems.append(f"position starts at {call['pos_start']}, cache length is {past_len}")
        expected_end = past_len + input_len - 1
        if call["pos_end"] != expected_end:
            problems.append(f"position ends at {call['pos_end']}, expected {expected_end}")

    if call["mask_len"] is not None:
        expected_mask_len = past_len + input_len
        if call["mask_len"] != expected_mask_len:
            problems.append(f"mask length {call['mask_len']}, expected {expected_mask_len}")
        if call["mask_zeros"] != 0:
            problems.append(f"mask hides {call['mask_zeros']} positions")

    return problems


def top1_margin(logits: torch.Tensor) -> torch.Tensor:
    """Per position: largest logit minus second-largest logit."""
    top2 = logits.float().topk(2, dim=-1).values
    return top2[:, 0] - top2[:, 1]


def logit_agreement(logits_a: torch.Tensor, logits_b: torch.Tensor,
                    decisive_margin: float = 1.0) -> Dict[str, float]:
    """Compare two [positions, vocab] logit tensors computed for the same tokens.

    logits_b is the reference (the text arm). A position is "decisive" when the
    reference's top-1 logit beats its runner-up by at least decisive_margin.
    Rounding noise (bf16) can flip near-ties, but not decisive positions.

    Returns:
      n_positions          number of positions compared
      top1_agree           fraction of positions where the argmax token is the same
      n_decisive           number of decisive positions
      top1_agree_decisive  the same fraction over decisive positions only (1.0 if none)
      max_abs_diff         largest absolute logit difference anywhere
      mean_kl              mean KL(softmax(a) || softmax(b)) over positions, in nats
      max_kl               largest per-position KL
    """
    if logits_a.shape != logits_b.shape:
        raise ValueError(f"shape mismatch: {tuple(logits_a.shape)} vs {tuple(logits_b.shape)}")
    if logits_a.dim() != 2:
        raise ValueError("expected [positions, vocab] tensors")

    a = logits_a.float()
    b = logits_b.float()

    top1_a = a.argmax(dim=-1)
    top1_b = b.argmax(dim=-1)
    same_top1 = top1_a == top1_b
    top1_agree = same_top1.float().mean().item()

    decisive = top1_margin(b) >= decisive_margin
    n_decisive = int(decisive.sum().item())
    if n_decisive > 0:
        top1_agree_decisive = same_top1[decisive].float().mean().item()
    else:
        top1_agree_decisive = 1.0

    max_abs_diff = (a - b).abs().max().item()

    log_p = torch.log_softmax(a, dim=-1)
    log_q = torch.log_softmax(b, dim=-1)
    kl_per_position = (log_p.exp() * (log_p - log_q)).sum(dim=-1)

    return {
        "n_positions": int(a.shape[0]),
        "top1_agree": top1_agree,
        "n_decisive": n_decisive,
        "top1_agree_decisive": top1_agree_decisive,
        "max_abs_diff": max_abs_diff,
        "mean_kl": kl_per_position.mean().item(),
        "max_kl": kl_per_position.max().item(),
    }


def kv_difference(kv_a: Sequence, kv_b: Sequence) -> Dict[str, float]:
    """Compare two caches given as sequences of (K, V) pairs, one per layer.

    Each K and V is [batch, heads, seq, head_dim]. Returns the largest
    absolute difference over all layers, and the relative error
    ||a - b|| / ||a|| over everything.
    """
    if len(kv_a) != len(kv_b):
        raise ValueError(f"layer count mismatch: {len(kv_a)} vs {len(kv_b)}")

    max_abs = 0.0
    diff_sq = 0.0
    ref_sq = 0.0
    for (k_a, v_a), (k_b, v_b) in zip(kv_a, kv_b):
        if k_a.shape != k_b.shape or v_a.shape != v_b.shape:
            raise ValueError(f"tensor shape mismatch: {tuple(k_a.shape)} vs {tuple(k_b.shape)}")
        for t_a, t_b in ((k_a, k_b), (v_a, v_b)):
            t_a = t_a.float()
            t_b = t_b.float()
            max_abs = max(max_abs, (t_a - t_b).abs().max().item())
            diff_sq += (t_a - t_b).pow(2).sum().item()
            ref_sq += t_a.pow(2).sum().item()

    relative_error = (diff_sq ** 0.5) / max(ref_sq ** 0.5, 1e-12)
    return {"max_abs_diff": max_abs, "relative_error": relative_error}


def row_mean_kl_max(row: dict) -> float:
    """Largest per-hop mean KL in one question's hop comparisons (0.0 if none)."""
    values = []
    for comp in row["hop_comparisons"]:
        if "logits" in comp:
            values.append(comp["logits"]["mean_kl"])
    if not values:
        return 0.0
    return max(values)


def pooled_top1(rows: Sequence[dict]) -> Dict[str, object]:
    """Top-1 agreement pooled over every compared position of every question and hop.

    Reports it twice: over all positions, and over decisive positions only.
    """
    n_all = 0
    agree_all = 0.0
    n_decisive = 0
    agree_decisive = 0.0
    for row in rows:
        for comp in row["hop_comparisons"]:
            if "logits" not in comp:
                continue
            logits = comp["logits"]
            n_all += logits["n_positions"]
            agree_all += logits["top1_agree"] * logits["n_positions"]
            n_decisive += logits["n_decisive"]
            agree_decisive += logits["top1_agree_decisive"] * logits["n_decisive"]

    result = {"n_positions_all": n_all, "n_positions_decisive": n_decisive,
              "top1_agree_all_positions": None, "top1_agree_decisive_positions": None}
    if n_all > 0:
        result["top1_agree_all_positions"] = agree_all / n_all
    if n_decisive > 0:
        result["top1_agree_decisive_positions"] = agree_decisive / n_decisive
    return result


def gate_verdict(rows: Sequence[dict],
                 min_answer_agreement: float = 0.95,
                 min_top1_agreement: float = 0.99,
                 max_mean_kl: Optional[float] = None) -> Dict[str, object]:
    """Pass/fail for gate A1, from the per-question rows of a run.

    Each row needs:
      same_parsed_answer   bool, cache arm and text arm gave the same answer
      top1_agree_min       lowest DECISIVE-position top-1 agreement over this
                           question's hops (see logit_agreement)
      n_continuity_problems, n_length_problems   ints

    The rules are fixed before the GPU run:
      1. no position/mask continuity problems and no length mismatches;
      2. the parsed final answer agrees on >= min_answer_agreement of questions;
      3. decisive-position top-1 agreement >= min_top1_agreement on every question;
      4. if max_mean_kl is given: every question's largest per-hop mean KL
         (row_mean_kl_max) is <= max_mean_kl.
    """
    n = len(rows)
    if n == 0:
        return {"passed": False, "reason": "no rows"}

    n_same = sum(1 for r in rows if r["same_parsed_answer"])
    answer_agreement = n_same / n
    n_low_top1 = sum(1 for r in rows if r["top1_agree_min"] < min_top1_agreement)
    n_continuity = sum(r["n_continuity_problems"] for r in rows)
    n_length = sum(r["n_length_problems"] for r in rows)

    failures: List[str] = []
    if n_continuity > 0:
        failures.append(f"{n_continuity} position/mask continuity problems")
    if n_length > 0:
        failures.append(f"{n_length} cache-length mismatches")
    if answer_agreement < min_answer_agreement:
        failures.append(f"answer agreement {answer_agreement:.3f} < {min_answer_agreement}")
    if n_low_top1 > 0:
        failures.append(f"{n_low_top1} questions with top-1 agreement < {min_top1_agreement}")

    n_high_kl = None
    if max_mean_kl is not None:
        n_high_kl = sum(1 for r in rows if row_mean_kl_max(r) > max_mean_kl)
        if n_high_kl > 0:
            failures.append(f"{n_high_kl} questions with mean KL > {max_mean_kl}")

    return {
        "passed": len(failures) == 0,
        "n_questions_high_kl": n_high_kl,
        "n_questions": n,
        "n_same_parsed_answer": n_same,
        "answer_agreement": answer_agreement,
        "n_questions_low_top1": n_low_top1,
        "n_continuity_problems": n_continuity,
        "n_length_problems": n_length,
        "failures": failures,
    }


def first_divergence(ids_a: Sequence[int], ids_b: Sequence[int]) -> Optional[int]:
    """Index of the first differing token, or None if the two lists are equal."""
    for i, (a, b) in enumerate(zip(ids_a, ids_b)):
        if a != b:
            return i
    if len(ids_a) != len(ids_b):
        return min(len(ids_a), len(ids_b))
    return None
