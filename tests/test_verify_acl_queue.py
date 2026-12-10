"""verify_acl_queue.smoke_fanin_order: agreement is reported, mechanical checks stay hard (CPU, synthetic logs)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("verify_acl_queue", Path(__file__).resolve().parent.parent / "scripts" / "verify_acl_queue.py")
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def rows(pred, order=(1, 0), n=10):
    return {q: {"predicted": pred(q), "f1": 1.0, "skip_reason": None,
                "audit_logs": [{"mode": "merge", "child_cache_lens": [5, 5], "child_order": list(order)}]} for q in range(n)}


def run(monkeypatch, rev_pred, ref_pred, order=(1, 0)):
    v.failures.clear()

    def fake(root, model, layout, arm, relay="cache", n_children=2):
        if root == v.PAPER2:
            return rows(ref_pred)
        return rows(rev_pred, order)
    monkeypatch.setattr(v, "log_rows", fake)
    v.smoke_fanin_order(10)
    return list(v.failures)


def test_low_agreement_is_only_a_warning(monkeypatch, capsys):
    failures = run(monkeypatch, lambda q: "a" if q < 5 else "b", lambda q: "a")   # 5/10 agree
    assert failures == []
    assert "WARNING" in capsys.readouterr().out


def test_full_agreement_passes_without_warning(monkeypatch, capsys):
    assert run(monkeypatch, lambda q: "a", lambda q: "a") == []
    assert "WARNING" not in capsys.readouterr().out


def test_wrong_child_order_still_fails(monkeypatch):
    assert run(monkeypatch, lambda q: "a", lambda q: "a", order=(0, 1))


def test_empty_prediction_still_fails(monkeypatch):
    assert run(monkeypatch, lambda q: "", lambda q: "a")


def test_delegation_row_without_answer_passes_only_if_out_of_turns():
    def mk(pred, turns):
        return {q: {"predicted": pred, "f1": 0.0, "skip_reason": None, "hit_max_turns": turns} for q in range(10)}
    v.failures.clear()
    v.row_hygiene("x", mk("", True), 10, delegation=True)
    assert v.failures == []                      # ran out of turns: no answer is legitimate
    v.row_hygiene("x", mk("", False), 10, delegation=True)
    assert v.failures                            # finished but empty: a real failure
    v.failures.clear()
    v.row_hygiene("x", mk("", True), 10)         # the fan-in rule stays strict
    assert v.failures


def test_token_limit_rule_follows_the_models_own_k2_rate():
    rows = {q: {"predicted": "a", "f1": 1.0, "skip_reason": None, "hit_limit_agent0": q < 6} for q in range(10)}   # 60% hit
    v.failures.clear()
    v.row_hygiene("x", rows, 10)                      # fixed 20% rule fails
    assert v.failures
    v.failures.clear()
    v.row_hygiene("x", rows, 10, limit_ref=0.36)      # Qwen3-8B K=2 rate 36% + 35% slack = 71%: passes
    assert v.failures == []
    rows = {q: dict(r, hit_limit_agent0=q < 8) for q, r in rows.items()}   # 80% hit
    v.row_hygiene("x", rows, 10, limit_ref=0.36)
    assert v.failures


def test_batch3_smoke_reads_the_2wiki_logs_and_passes_dataset_through(monkeypatch):
    seen = []

    def fake(root, model, layout, arm, relay="cache", n_children=2, dataset="hotpotqa"):
        seen.append((layout, arm, relay, dataset))
        if root == v.PAPER2 or dataset == "hotpotqa":
            return {q: {"predicted": "a", "f1": 1.0, "skip_reason": None, "hit_limit_agent0": False,
                        "agents": [{}, {}, {}], "audit_logs": [{"mode": "merge", "child_cache_lens": [5, 5]}]} for q in range(10)}
        return {q: {"predicted": "a", "f1": 1.0, "skip_reason": None, "agents": [{}, {}, {}],
                    "audit_logs": [{"mode": "merge", "child_cache_lens": [5, 5]}]} for q in range(10)}
    monkeypatch.setattr(v, "log_rows", fake)
    v.failures.clear()
    v.smoke_fanin_2wiki(10)
    assert v.failures == []
    assert ("fanin", "merge_right_aligned", "cache", "2wiki") in seen and ("fanin", "real", "text", "2wiki") in seen


def test_batch3_smoke_fails_when_a_2wiki_merge_log_has_the_wrong_child_count(monkeypatch):
    def fake(root, model, layout, arm, relay="cache", n_children=2, dataset="hotpotqa"):
        return {q: {"predicted": "a", "f1": 1.0, "skip_reason": None, "agents": [{}, {}, {}],
                    "audit_logs": [{"mode": "merge", "child_cache_lens": [5, 5, 5]}]} for q in range(10)}
    monkeypatch.setattr(v, "log_rows", fake)
    v.failures.clear()
    v.smoke_fanin_2wiki(10)
    assert v.failures
