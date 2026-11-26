"""CPU tests for scripts/arm_parity_audit.py and scripts/arm_parity_report.py (fake tokenizers, tiny model)."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, TemplateTokenizer, build_probe_context, fake_question  # noqa: E402

audit = importlib.import_module("arm_parity_audit")
report = importlib.import_module("arm_parity_report")


def fake_context(style: str, default_penalty=None) -> dict:
    model, tokenizer, special = build_probe_context(style)
    return {"name": f"fake-{style}", "tokenizer": tokenizer, "model": model, "eos_ids": STOP_IDS[style],
            "special": special, "default_repetition_penalty": default_penalty}


@pytest.fixture(scope="module")
def contexts():
    return {"Qwen2.5-7B": fake_context("qwen", 1.05), "Qwen3-8B": fake_context("qwen"),
            "Mistral-7B": fake_context("mistral")}


@pytest.fixture(scope="module")
def chain(contexts):
    questions = [fake_question(0), fake_question(1)]
    donors = [fake_question(2), fake_question(3), fake_question(4)]
    return {label: audit.chain_findings(context, questions, donors) for label, context in contexts.items()}


# ── small helpers of the audit script ───────────────────────────────────────

def test_median_of():
    assert audit.median_of([]) is None
    assert audit.median_of([5, 1, 3]) == 3.0
    assert audit.median_of([1, 2, 3, 4]) == 2.5


def test_headline_paired_n_and_padded_counts(tmp_path):
    path = tmp_path / "audit.json"
    path.write_text(json.dumps([{"paired": {"paired_n": 92}}, {"paired": {"paired_n": 288}}]))
    assert audit.headline_paired_n(path) == [92, 288]
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"A_nopass_audit_mismatched": {"per_sample": [
        {"audit_logs": [{"shape_resized": True}, {"shape_resized": True}]}, {"audit_logs": [{"shape_resized": False}]}]}}))
    assert audit.padded_saved_run_counts(results) == {"hops": 3, "resized": 2}


def test_rlm_line_refs_point_into_the_real_source():
    refs = audit.rlm_line_refs()["splice_branch"]
    assert "lakv/rlm_repl_kv.py line" in refs and "None" not in refs


def test_length_matched_findings_with_a_fake_loader():
    samples = [{"audit_logs": [{"len_ratio": 0.97, "target_cache_len": 1000}]},
               {"audit_logs": [{"len_ratio": 1.04, "target_cache_len": 3000}]},
               {"audit_logs": [{"skipped": True}]}]
    cells = [{"name": "cell", "arms": {"wrong": {}}}]
    rows = audit.length_matched_findings(cells, lambda spec: {"per_sample": samples})
    assert rows == [{"cell": "cell", "n": 3, "n_skipped": 1, "ratio_min": 0.97, "ratio_max": 1.04,
                     "target_len_median": 2000.0}]


def test_text_relay_findings_uses_model_defaults(contexts):
    findings = audit.text_relay_findings(contexts)
    assert findings["text_agent_final_budget"] == 1536 and findings["kv_arms_final_budget"] == 512
    assert findings["per_model"]["Qwen2.5-7B"]["text_relay_effective_repetition_penalty"] == 1.05
    assert findings["per_model"]["Mistral-7B"]["text_relay_effective_repetition_penalty"] == 1.0


def test_enable_tf32_callers_and_strip_ids(tmp_path):
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "a.py").write_text("def enable_tf32(x):\n    pass\n\nenable_tf32(True)\n")
    assert audit.enable_tf32_callers(package) == [str(Path("pkg") / "a.py") + ":4"]
    stripped = audit.strip_ids({"a": {"receiver_prompt_ids": [1], "keep": [{"hop_records": 1, "x": 2}]}})
    assert stripped == {"a": {"keep": [{"x": 2}]}}


def test_load_model_context_with_patched_transformers(monkeypatch):
    import transformers

    tokenizer = TemplateTokenizer("mistral")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    monkeypatch.setattr(transformers.GenerationConfig, "from_pretrained",
                        lambda *a, **k: SimpleNamespace(eos_token_id=2, repetition_penalty=None))
    context = audit.load_model_context("any")
    assert context["eos_ids"] == [2] and context["special"]["<s>"] == 1
    assert context["default_repetition_penalty"] is None


# ── chain findings ──────────────────────────────────────────────────────────

def test_chain_findings_reports_the_known_differences(chain):
    for label, found in chain.items():
        assert found["receiver_prompts_identical_across_arms"] is True
        assert found["stop_sets_equal"] is True
        assert found["false_claims_per_hop"]["none"] == [2, 2] and found["false_claims_per_hop"]["real"] == [0, 0]
        assert found["stops"]["arms"]["real"]["final_budget"] == 512, label


def test_stop_and_budget_facts_read_the_experiment_settings(contexts):
    facts = audit.stop_and_budget_facts(contexts["Qwen3-8B"])
    assert set(facts["arms"]) == set(audit.ARM_CONFIGS)
    assert all(a["repetition_penalty"] == 1.05 and a["do_sample"] is False for a in facts["arms"].values())


def test_prompt_ids_identical_helper(chain):
    probes = chain["Mistral-7B"]["probes"]
    assert audit.prompt_ids_identical(probes, 0, 0) is True


def test_a1_text_arm_has_the_same_bos_positions_as_the_real_cache_arm(contexts, chain):
    result = audit.a1_text_arm_bos(contexts["Mistral-7B"], fake_question(0))
    real = chain["Mistral-7B"]["probes"]["real"][0]["hops"]
    assert result["has_bos_token"] is True
    for entry, text_hop in zip(real, result["hops"]):
        assert entry["positions"]["<s>"] == text_hop["bos_positions"]


# ── RLM findings ────────────────────────────────────────────────────────────

def fake_rlm_records():
    def session(idx, calls, text="Paris"):
        return {"idx": idx, "llm_query_calls": calls, "child_texts": [text] * calls if calls else [],
                "audit_logs": [{"donor_cache_len": 7}] if calls else [],
                "turn_texts": ["```python\nr = llm_query('x')\n```", "```python\nprint(r)\n```"] if calls else []}
    base = [session(0, 0), session(1, 0), session(2, 1), session(3, 2), session(4, 1)]
    return {arm: [dict(r) for r in base] for arm, _s, _c in audit.RLM_ARMS}


def test_rlm_findings_with_fake_records():
    records = fake_rlm_records()
    tokenizers = {"Qwen2.5-7B": TemplateTokenizer("qwen"), "Qwen3-8B": TemplateTokenizer("qwen"),
                  "Mistral-7B": TemplateTokenizer("mistral")}
    findings = audit.rlm_findings(records, tokenizers)
    assert findings["session_indices"] == [2, 3, 4]
    assert findings["first_sessions_without_delegation"] == [0, 1]
    assert {c["arm"] for c in findings["compositions"]} == {arm for arm, _s, _c in audit.RLM_ARMS}
    assert findings["marker_and_cue"]["Mistral-7B"]["marker_text"] == "[/INST]"
    assert findings["sandbox_path"]["real"]["assign_return_to_variable"] == 3
    wrong = [c for c in findings["compositions"] if c["arm"] == "wrong"][0]
    assert wrong["spliced_positions"] == 7


def test_load_rlm_arm_records_maps_arms_to_sources():
    sources = {"ladder": {"text": [{"idx": 0}, {"idx": 60}], "kv": [{"idx": 1}], "kv_audit_zeroed": [{"idx": 2}],
                          "kv_audit_random": [{"idx": 3}], "kv_audit_mismatched": [{"idx": 4}]},
               "dropped": {"kv_audit_dropped": [{"idx": 5}]}, "lm": {"kv_audit_length_matched": [{"idx": 6}]}}
    module = SimpleNamespace(load_sources=lambda archive: sources)
    arms = audit.load_rlm_arm_records(module, "archive")
    assert arms["text"] == [{"idx": 0}] and arms["none"] == [{"idx": 5}] and arms["wrong"] == [{"idx": 6}]


def test_precision_findings_on_this_machine():
    findings = audit.precision_findings()
    assert findings["flags"]["torch.backends.cuda.matmul.allow_tf32"] in (True, False)
    assert findings["repo_setters"] == []
    assert any("import_utils.py" in hit["file"] for hit in findings["package_setters"])
    assert any("training_args.py" in caller for caller in findings["enable_tf32_callers"])


# ── the rendered report ─────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def findings(contexts, chain, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("report")
    (tmp / "audit.json").write_text(json.dumps([{"paired": {"paired_n": 92}}, {"paired": {"paired_n": 288}}]))
    records = fake_rlm_records()
    tokenizers = {label: context["tokenizer"] for label, context in contexts.items()}
    return {"chain": chain,
            "mistral_a1_text_arm": audit.a1_text_arm_bos(contexts["Mistral-7B"], fake_question(0)),
            "rlm": audit.rlm_findings(records, tokenizers), "text_relay": audit.text_relay_findings(contexts),
            "length_matched": [{"cell": "c1", "n": 100, "n_skipped": 8, "ratio_min": 0.95, "ratio_max": 1.05,
                                "target_len_median": 1700.0}],
            "precision": audit.precision_findings(), "cell_names": ["cell one", "cell two"],
            "headline_paired_n": audit.headline_paired_n(tmp / "audit.json"),
            "padded_saved_run": {"hops": 200, "resized": 200}}


def test_difference_table_lists_d1_to_d11_with_computed_numbers(findings):
    rows = report.difference_rows(findings)
    assert [row[0] for row in rows] == [f"D{i}" for i in range(1, 12)]
    d1 = rows[0][1]
    assert "unique prompt ids" in d1 and "Mistral-7B:" in d1
    assert "200 of 200" in rows[7][1]
    assert "92 / 288" in rows[8][5]
    assert all(len(row) == 6 for row in rows)


def test_full_report_has_every_section_and_no_unfilled_placeholders(findings):
    text = report.render_report(findings)
    for heading in ("## 1. Differences found", "## 2. Checked and found equal", "## 3. Receiver input per arm",
                    "## 4. Mistral BOS", "## 5. Proposed fixes", "## 6. TF32"):
        assert heading in text
    assert "{" not in text.replace("{}", "") or "{'" in text   # no f-string braces left over
    assert "**Yes: the A1 text arm contains the same mid-sequence BOS tokens" in text
    assert "2 cells x 3 arms = 6 cell-arm results" in text


def test_small_report_helpers(findings):
    assert report.model_has_bos(findings, "Mistral-7B") is True
    assert report.model_has_bos(findings, "Qwen3-8B") is False
    assert report.join_values([1, 2]) == "1 / 2"
    assert "Qwen2.5-7B: 1.05" in report.per_model_penalty(findings)
    assert report.false_claims_text(findings).startswith("real: 0/0")
    row = report.hop_table_row("none", report.hop_entries(findings, "Qwen3-8B", "none")[0], False)
    assert row.startswith("| none | 1 | 0 | 0 | no BOS token in this tokenizer")
    assert report.a1_bos_verdict(findings).startswith("**Yes")
    findings_bad = dict(findings, mistral_a1_text_arm={"hops": [{"hop": 1, "input_len": 1, "bos_positions": [9]}] * 2})
    assert report.a1_bos_verdict(findings_bad).startswith("**No")
