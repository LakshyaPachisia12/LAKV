"""scripts/modal_exp2a.py without launching anything: commands, GPU grouping, smoke gate, and flags the real script accepts."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import modal_exp2a as w  # noqa: E402


def test_two_runs_per_model_with_the_local_queues_settings():
    cmds = w.build_commands(["olmo2", "llama31"], smoke=False)
    assert len(cmds) == 4
    for summary, argv in cmds:
        assert argv[:2] == ["python", "scripts/attention_mass.py"]
        assert argv[argv.index("--pct") + 1] == "10" and argv[argv.index("--n") + 1] == "20"
        assert argv[argv.index("--dataset") + 1] == "hotpotqa" and argv[argv.index("--output_dir") + 1] == w.OUT_DIR
        assert summary.startswith(w.OUT_DIR + "/")
    intact, zeroed = cmds[0], cmds[1]
    assert "--logits" in intact[1] and intact[1][intact[1].index("--condition") + 1] == "intact"
    assert "--logits" not in zeroed[1] and zeroed[1][zeroed[1].index("--condition") + 1] == "zeroed"
    # the file names are the ones analyze_exp2a.py reads
    assert intact[0].endswith("OLMo-2-1124-7B-Instruct_hotpotqa_intact10_logits.summary.json")
    assert zeroed[0].endswith("OLMo-2-1124-7B-Instruct_hotpotqa_zeroed10.summary.json")


def test_smoke_uses_two_questions_and_its_own_folder():
    for summary, argv in w.build_commands(["qwen25_14b"], smoke=True):
        assert argv[argv.index("--n") + 1] == str(w.SMOKE_N) and argv[argv.index("--output_dir") + 1] == w.SMOKE_OUT_DIR
        assert summary.startswith(w.SMOKE_OUT_DIR + "/")


def test_gpu_types_are_not_mixed_and_bad_names_are_refused():
    assert w.GPU_FOR_MODEL == {"olmo2": "L40S", "llama31": "L40S", "qwen25_14b": "A100-80GB"}
    with pytest.raises(SystemExit):
        w.build_commands(["llama31", "qwen25_14b"], smoke=False)
    with pytest.raises(SystemExit):
        w.build_commands(["mistral"], smoke=False)
    with pytest.raises(SystemExit):
        w.build_commands([], smoke=False)


def test_every_flag_exists_in_attention_mass_and_the_default_stem_matches():
    source = (ROOT / "scripts" / "attention_mass.py").read_text(encoding="utf-8")
    flags = set(re.findall(r'add_argument\("(--[a-z_0-9]+)"', source))
    import attention_mass as am
    for key in w.MODELS:
        for summary, argv in w.build_commands([key], smoke=False):
            assert {a for a in argv if a.startswith("--")} <= flags
            condition = argv[argv.index("--condition") + 1]
            stem = am.output_stem(w.MODELS[key], "hotpotqa", condition, w.PCT, logits="--logits" in argv)
            assert summary == f"{w.OUT_DIR}/{stem}.summary.json"


def _write(out, key, condition, n, intact_mass=0.1, zeroed_mass=0.4, layers=4, with_logits=True):
    path = Path(w.summary_path(str(out), key, condition))
    path.parent.mkdir(parents=True, exist_ok=True)
    mass = intact_mass if condition == "intact" else zeroed_mass
    body = {"n_questions": n, "mass_damaged_mean": mass, "mass_damaged_per_layer": [mass] * layers}
    if condition == "intact" and with_logits:
        body["frac_below_zero_kept_per_layer"] = [0.3] * layers
    path.write_text(json.dumps(body), encoding="utf-8")


def test_smoke_gate_passes_good_summaries_and_names_each_problem(tmp_path):
    for c in ("intact", "zeroed"):
        _write(tmp_path, "olmo2", c, 2)
    assert w.check_summaries(str(tmp_path), ["olmo2"], 2) == []
    assert any("missing" in p for p in w.check_summaries(str(tmp_path), ["olmo2", "llama31"], 2))
    _write(tmp_path, "llama31", "intact", 1)
    _write(tmp_path, "llama31", "zeroed", 2, zeroed_mass=0.05)
    problems = " | ".join(w.check_summaries(str(tmp_path), ["llama31"], 2))
    assert "n_questions 1" in problems and "below intact" in problems
    _write(tmp_path, "qwen25_14b", "intact", 2, with_logits=False)
    _write(tmp_path, "qwen25_14b", "zeroed", 2, zeroed_mass=1.5)
    problems = " | ".join(w.check_summaries(str(tmp_path), ["qwen25_14b"], 2))
    assert "no logit distribution" in problems and "outside [0, 1]" in problems


def test_zeroed_below_intact_is_allowed_for_qk_norm_models_only(tmp_path):
    for key in ("olmo2", "llama31"):
        stem = f"{w.MODELS[key].split('/')[-1]}_hotpotqa_"
        for cond, mass in (("intact10_logits", 0.12), ("zeroed10", 0.08)):
            body = dict(n_questions=2, mass_damaged_mean=mass, mass_damaged_per_layer=[mass] * 3)
            if cond.startswith("intact"):
                body["frac_below_zero_kept_per_layer"] = [0.3] * 3
            (tmp_path / f"{stem}{cond}.summary.json").write_text(json.dumps(body), encoding="utf-8")
    assert w.check_summaries(str(tmp_path), ["olmo2"], 2) == []
    assert any("below intact" in p for p in w.check_summaries(str(tmp_path), ["llama31"], 2))
