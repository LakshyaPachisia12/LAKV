"""Timeout bookkeeping for RLM delegation transcripts (tested in tests/test_timeouts.py).

An RLM session "times out" when it uses all its turns without calling
final_answer (hit_max_turns = True). Separately, a single turn or delegated
call can hit its own token cap. Records are the dicts saved in
results/rlm_kv_check/*/transcripts.json ("records" -> channel -> list).
"""

from typing import Callable, Dict, List, Sequence, Set, Tuple


def is_skipped(record: dict) -> bool:
    """True when an audit arm had no donor for this question (it never ran)."""
    if record.get("skipped"):
        return True
    for log in record.get("audit_logs") or []:
        if log.get("skipped"):
            return True
    return False


def scored_records(records: Sequence[dict], max_idx: int) -> List[dict]:
    """Records with idx < max_idx that actually ran."""
    kept = []
    for record in records:
        if record["idx"] >= max_idx:
            continue
        if is_skipped(record):
            continue
        kept.append(record)
    return kept


def outcomes_and_timeouts(records: Sequence[dict]) -> Tuple[Dict[int, int], Set[int]]:
    """{idx: 1 if exact match else 0} and the set of idx that hit the turn budget."""
    outcomes = {}
    timeouts = set()
    for record in records:
        outcomes[record["idx"]] = 1 if record.get("em") else 0
        if record.get("hit_max_turns"):
            timeouts.add(record["idx"])
    return outcomes, timeouts


def token_lengths(texts: Sequence[str], count_tokens: Callable[[str], int]) -> List[int]:
    lengths = []
    for text in texts:
        lengths.append(count_tokens(text or ""))
    return lengths


def cap_summary(records: Sequence[dict], count_tokens: Callable[[str], int],
                root_cap: int, child_cap: int, slack: int = 2) -> Dict[str, int]:
    """Longest outputs and token-cap hits over all root turns and delegated calls.

    A turn counts as hitting its cap when its re-tokenized length is >= cap - slack
    (re-tokenizing decoded text can differ from the generated ids by a token or two).
    """
    longest_root = 0
    longest_child = 0
    root_hits = 0
    child_hits = 0
    for record in records:
        for n_tokens in token_lengths(record.get("turn_texts") or [], count_tokens):
            longest_root = max(longest_root, n_tokens)
            if n_tokens >= root_cap - slack:
                root_hits += 1
        for n_tokens in token_lengths(record.get("child_texts") or [], count_tokens):
            longest_child = max(longest_child, n_tokens)
            if n_tokens >= child_cap - slack:
                child_hits += 1
    return {"longest_root_turn_tokens": longest_root, "longest_child_call_tokens": longest_child,
            "root_turns_at_cap": root_hits, "child_calls_at_cap": child_hits}


def accuracy_two_ways(outcomes: Dict[int, int], timeouts: Set[int]) -> Dict[str, object]:
    """Accuracy (%) with timeouts counted as wrong, and with timed-out questions excluded."""
    n = len(outcomes)
    n_correct = sum(outcomes.values())
    finished = [idx for idx in outcomes if idx not in timeouts]
    n_correct_finished = sum(outcomes[idx] for idx in finished)
    as_wrong = 100.0 * sum(outcomes[i] for i in outcomes if i not in timeouts) / n if n else None
    excluded = 100.0 * n_correct_finished / len(finished) if finished else None
    return {"n": n, "n_correct": n_correct, "n_finished": len(finished),
            "acc_timeouts_as_wrong": as_wrong, "acc_timeouts_excluded": excluded}


def finished_indicator(outcomes: Dict[int, int], timeouts: Set[int]) -> Dict[int, int]:
    """{idx: 1 if the session finished, 0 if it timed out}, for timeout-rate McNemar tests."""
    indicator = {}
    for idx in outcomes:
        indicator[idx] = 0 if idx in timeouts else 1
    return indicator


def timeout_indicator(outcomes: Dict[int, int], timeouts: Set[int]) -> Dict[int, int]:
    """{idx: 1 if the session timed out, 0 if it finished}, for timeout-rate McNemar tests."""
    indicator = {}
    for idx in outcomes:
        indicator[idx] = 1 if idx in timeouts else 0
    return indicator


def timeout_pair_tests(indicators: Dict[str, Dict[int, int]],
                       pairs: Sequence[Tuple[str, str]]) -> List[dict]:
    """Exact McNemar on the timed-out indicator for each (first, second) pair.

    b = first arm timed out and second finished; c = the reverse. Only questions
    both arms have are used (so a pair with the length-matched arm uses its 48).
    Holm-adjusted p-values over the whole list are added as p_holm.
    """
    from harness.stats import exact_mcnemar_p, holm_adjust, paired_counts

    results = []
    for first, second in pairs:
        counts = paired_counts(indicators[first], indicators[second])
        n = counts["n"]
        results.append({
            "first": first, "second": second, "n": n,
            "timeout_rate_first": 100.0 * (counts["both"] + counts["a_only"]) / n,
            "timeout_rate_second": 100.0 * (counts["both"] + counts["b_only"]) / n,
            "b": counts["a_only"], "c": counts["b_only"],
            "p": exact_mcnemar_p(counts["a_only"], counts["b_only"]),
        })
    adjusted = holm_adjust([r["p"] for r in results])
    for result, p_holm in zip(results, adjusted):
        result["p_holm"] = p_holm
    return results
