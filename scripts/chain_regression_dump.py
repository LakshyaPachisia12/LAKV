"""Dump the non-thinking chain arms on the tiny model (CPU) for the tree in argv[1], to the JSON file argv[2]. Run it once in a checkout of exp/matrix-runner and once in HEAD, then diff the two files (P2 regression check, 2026-12-01: identical)."""
import json
import sys
import tempfile
from pathlib import Path

tree = Path(sys.argv[1])
sys.path.insert(0, str(tree))
sys.path.insert(0, str(tree / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, RoundTripTokenizer, fake_question  # noqa: E402
from harness import condition_runner as runner  # noqa: E402
from harness.arm_parity import force_stop_at_step, make_tiny_model  # noqa: E402
from harness.condition_plan import make_plan  # noqa: E402

assert Path(runner.__file__).resolve().is_relative_to(tree.resolve()), runner.__file__


def sample(index):
    question = fake_question(1).replace("1", str(index))
    return {"question": question, "answer": "Paris", "gold_titles": [f"A{index}", f"B{index}"]}


ARMS = [("real", "cache"), ("none", "cache"), ("wrong", "cache"), ("zeroed", "cache"), ("random", "cache"), ("real", "text")]
out = {}
tmp = Path(tempfile.mkdtemp())
for arm, relay in ARMS:
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    force_stop_at_step(model, STOP_IDS["qwen"][0], 6)
    context = runner.RunContext(model=model, tokenizer=RoundTripTokenizer("qwen"), data=[sample(i) for i in range(8)],
                                device="cpu", log_root=tmp / f"logs_{arm}_{relay}", pool_root=tmp / f"pools_{arm}_{relay}",
                                donor_start=4, donor_count=4)
    params = {"model": "org/tiny", "dataset": "hotpotqa", "layout": "chain", "relay": relay, "arm": arm,
              "prompt_template": "v2_neutral_b", "max_new_tokens": 8, "few_shot": 0}
    plan = make_plan(params)
    results = runner.run_plan(plan, params, [0, 1, 2], 0, context)
    rows = runner.read_log(runner.condition_log_path(plan, 0, context.log_root))
    out[f"{arm}@{relay}"] = [{"qid": r["qid"], "score": r["score"], "predicted": r["predicted"], "skip": r["skip_reason"],
                              "agents": [{"prompt_ids": a["prompt_ids"], "output": a["output"]} for a in r["agents"]]}
                             for r in rows]
Path(sys.argv[2]).write_text(json.dumps(out, sort_keys=True))
print({key: len(value) for key, value in out.items()})
