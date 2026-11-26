"""Writes tests/golden/pipeline_v1.json from the CURRENT pipeline. Run it only on code that has no protocol switches on.

It refuses to overwrite an existing golden file: the file's job is to stay as captured before the switches existed.

  python scripts/make_golden_pipeline_v1.py
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from arm_parity_fakes import TemplateTokenizer, fake_question  # noqa: E402
from harness.arm_parity import STOP_STEP, force_stop_at_step, make_tiny_model  # noqa: E402
from harness.golden import full_snapshot  # noqa: E402

GOLDEN = REPO / "tests" / "golden" / "pipeline_v1.json"
STYLES = ["qwen", "mistral"]
QUESTION_INDICES = [0, 1]
DONOR_INDICES = [2, 3, 4]


def make_model_factory(style: str):
    from arm_parity_fakes import STOP_IDS, VOCAB

    def factory():
        model = make_tiny_model(VOCAB, STOP_IDS[style])
        force_stop_at_step(model, STOP_IDS[style][0], STOP_STEP)
        return model

    return factory


def build_golden() -> dict:
    golden = {}
    for style in STYLES:
        questions = [fake_question(i) for i in QUESTION_INDICES]
        donors = [fake_question(i) for i in DONOR_INDICES]
        golden[style] = full_snapshot(make_model_factory(style), TemplateTokenizer(style), questions, donors)
    return golden


def main():
    if GOLDEN.exists():
        raise SystemExit(f"{GOLDEN} exists; not overwriting")
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(json.dumps(build_golden(), indent=1, sort_keys=True), encoding="utf-8")
    print(f"wrote {GOLDEN} ({GOLDEN.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
