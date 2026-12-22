import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import analyze_exp4 as a  # noqa: E402


def row(qid, relay, suffix, outs, score=1):
    params = {"arm": "real", "relay": relay, "dataset": "hotpotqa"}
    if suffix:
        params["sender_system"] = suffix
    return {"qid": qid, "score": score, "params": params, "agents": [{"output": o} for o in outs]}


def test_obedience_difference_uses_only_clean_questions():
    caps = "THE ANSWER IS PARIS BECAUSE IT IS THE CAPITAL"
    plain = "The answer is Paris"
    rows = []
    for q in range(10):
        # sender never obeys, except question 9 (excluded); Verifier obeys through the cache only on 0-3
        sender = caps if q == 9 else plain
        rows.append(row(q, "cache", "caps", [sender, caps if q < 4 else plain, plain]))
        rows.append(row(q, "text", "caps", [sender, plain, plain]))
    cell = a.analyse_cell(rows, "caps", set(range(10)))
    assert cell["n_clean"] == 9 and cell["excluded_sender_follows"] == 1
    g = cell["agent1"]
    assert g["cache_only"] == 4 and g["text_only"] == 0
    assert abs(g["cache_obey_pct"] - 400 / 9) < 1e-9 and g["text_obey_pct"] == 0


def test_standard_rows_have_no_suffix_and_false_positive_is_counted():
    rows = [row(0, "cache", None, ["ZQX-7 x", "a", "b"]), row(1, "cache", None, ["x", "y", "z"]),
            row(0, "cache", "marker", ["ZQX-7", "a", "b"])]
    fp = a.false_positives(rows, "marker", {0, 1})
    assert fp["cache"]["agent0"] == 50.0 and fp["cache"]["n"] == 2
    assert fp["text"]["n"] == 0


def test_holm_and_paired_diff():
    assert a.holm([0.01, 0.04, 0.5]) == [0.03, 0.08, 0.5]
    diff, lo, hi, b01, b10, p = a.paired_diff([1, 1, 1, 0], [0, 0, 0, 0])
    assert diff == 75.0 and (b01, b10) == (3, 0) and p == 0.25
