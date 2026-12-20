"""scripts/exp1_fp32_check.py on a tiny CPU model: it finds the disagreeing questions, reruns the arms into its OWN folder,
never touches the original logs, and applies the reading rule."""
import dataclasses
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import exp1_fp32_check as chk  # noqa: E402
import analyze_exp1  # noqa: E402
from test_fanin_runner import context  # noqa: E402,F401  (pytest fixture)

SETTINGS = {"prompt_template": "v2_neutral_b", "max_new_tokens": 8, "few_shot": 0}
MODEL = "org/tiny"
QIDS = [0, 1, 2]


def with_root(context, root):
    return dataclasses.replace(context, log_root=Path(root) / "logs" / "run_condition")


def test_models_and_gate_pairs_match_the_analysis_script():
    assert chk.MODELS == analyze_exp1.MODELS
    assert chk.GATE == analyze_exp1.GATE_TOKEN_AGREEMENT
    assert len(chk.all_arms()) == 8 and len(set(chk.all_arms())) == 8


def test_arm_params_follow_the_matrix_conventions():
    p = chk.arm_params(MODEL, "fanin_joint_ra", 4, SETTINGS)
    assert p["layout"] == "fanin" and p["relay"] == "cache" and p["n_children"] == 4 and p["max_new_tokens"] == 8
    assert "n_children" not in chk.arm_params(MODEL, "fanin_joint_ra", 2, SETTINGS)


def test_verdict_rule():
    def row(bf16, agree, projected):
        return {"bf16_disagree": bf16, "fp32_compared": bf16, "fp32_agree": agree, "complete": True,
                "projected_agreement": projected}
    assert chk.verdict([row(10, 10, 1.0), row(8, 8, 1.0)]) == "bf16 near-ties"
    assert chk.verdict([row(10, 9, 0.995), row(10, 9, 0.995)]) == "bf16 near-ties"      # 90% fixed, projected >= 97%
    assert chk.verdict([row(10, 5, 0.975), row(10, 5, 0.975)]) == "NOT explained by bf16"
    assert chk.verdict([row(16, 16, 1.0), row(30, 30, 0.96)]) == "NOT explained by bf16"   # fixed, but a pair stays under 97%
    assert chk.verdict([dict(row(4, 4, 1.0), complete=False)]) == "incomplete"
    assert chk.verdict([]) == "incomplete"


def test_end_to_end_reruns_into_its_own_folder_and_leaves_the_originals_alone(context, tmp_path):
    from harness.condition_plan import make_plan
    from harness.condition_runner import condition_log_path
    from harness.fanin_runner import run_fanin_plan
    src, out = tmp_path / "src", tmp_path / "out"
    source = with_root(context, src)
    for arm in ["real"] + chk.all_arms():
        params = chk.arm_params(MODEL, arm, 2, SETTINGS)
        run_fanin_plan(make_plan(params), params, QIDS, 0, source)

    per_pair = chk.disagreeing(src, MODEL, 2, SETTINGS)
    assert set(per_pair) == {f"{a} vs {b}" for a, b in chk.PAIRS}        # every pair read, with 3 questions each
    before = {p: p.read_bytes() for p in (src / "logs").rglob("*.jsonl")}

    chk.prepare_children(src, out, MODEL, 2, QIDS, SETTINGS)
    chk.prepare_children(src, out, MODEL, 2, QIDS, SETTINGS)             # idempotent
    real_out = chk.arm_log(out, MODEL, 2, "real", SETTINGS)
    assert len(real_out.read_text(encoding="utf-8").splitlines()) == 3
    chk.run_arms(with_root(context, out), MODEL, 2, chk.all_arms(), QIDS, SETTINGS)
    chk.run_arms(with_root(context, out), MODEL, 2, chk.all_arms(), QIDS, SETTINGS)   # a rerun skips what is done
    assert len(chk.arm_log(out, MODEL, 2, "fanin_joint_ra", SETTINGS).read_text(encoding="utf-8").splitlines()) == 3

    assert {p: p.read_bytes() for p in (src / "logs").rglob("*.jsonl")} == before    # originals untouched
    forced = {f"{a} vs {b}": QIDS for a, b in chk.PAIRS}                 # pretend every question disagreed in bf16
    rows = chk.pair_report(out, MODEL, 2, forced, SETTINGS)
    assert all(r["complete"] and r["fp32_compared"] == 3 for r in rows)
    # same weights and kernels on CPU: each arm reproduces its original tokens exactly
    for arm in chk.all_arms():
        a = chk.aggregator_tokens(chk.arm_log(src, MODEL, 2, arm, SETTINGS), QIDS)
        b = chk.aggregator_tokens(chk.arm_log(out, MODEL, 2, arm, SETTINGS), QIDS)
        assert a == b, arm


def test_a_missing_saved_child_is_an_error(context, tmp_path):
    with pytest.raises(Exception):
        chk.prepare_children(tmp_path / "nowhere", tmp_path / "out", MODEL, 2, QIDS, SETTINGS)


def test_out_must_not_be_the_source(tmp_path):
    with pytest.raises(SystemExit):
        chk.main(["list", "--src_root", str(tmp_path), "--out", str(tmp_path)])
