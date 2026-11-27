"""D7 token check on the real tokenizers (no weights, CPU): the text relay's input holds the cache arm's sender-turn tokens.

For 3 HotpotQA questions and each of Qwen2.5-7B-Instruct and Mistral-7B-Instruct-v0.3 (tokenizers from the local HF cache only),
for a turn that stopped by itself and for a turn that hit the token cap, prints the sender-turn token ids of the cache arm
(stop token included) and where the same ids sit in the text arm's tokenized input. See harness/d7_token_check.py.

  CUDA_VISIBLE_DEVICES= python scripts/check_d7_tokens.py
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from harness.d7_token_check import check_turn, sender_turn_ids  # noqa: E402
from harness.relay_scripts import stub_model  # noqa: E402
from lakv.evaluator import Evaluator  # noqa: E402
from lakv.protocol import ProtocolSwitches  # noqa: E402

MODELS = ["Qwen/Qwen2.5-7B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3"]
SWITCHES = ProtocolSwitches(fix_d3=True, fix_d1_hop0=True, fix_d1_receivers=True, fix_d4=True, fix_d7=True)
CAP_TOKENS = 12


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--dataset", default="hotpotqa", choices=["hotpotqa", "2wikimultihopqa"])
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--context", type=int, default=3, help="ids printed on each side of the sender turn")
    return parser.parse_args(argv)


def synthetic_turn_text(sample: dict) -> str:
    """A sender turn that reads like a Reasoner's: quotes nothing real, names the gold answer as the draft."""
    return f"The supporting sentences are in the passages above. Draft answer: {sample['answer']}."


def build_pipelines(model_name: str):
    """(tokenizer, chain pipeline, text pipeline), built on a stub model: prompts only, no weights."""
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    layers = AutoConfig.from_pretrained(model_name, local_files_only=True).num_hidden_layers
    eos = GenerationConfig.from_pretrained(model_name, local_files_only=True).eos_token_id
    evaluator = Evaluator(stub_model(layers, eos), tokenizer, device="cpu", switches=SWITCHES)
    chain_pipe, _ = evaluator._build_pipeline("A_nopass", None, dataset="hotpotqa", greedy=True)
    text_pipe, _ = evaluator._build_pipeline("text_agent_nopass", None, dataset="hotpotqa", greedy=True)
    return tokenizer, chain_pipe, text_pipe


def print_case(label: str, result: dict, context: int, stop_id: int) -> None:
    segment = result["cache_segment"]
    print(f"  [{label}] sender turn in the cache arm's stream ({len(segment)} ids, ends with the stop id {stop_id}: "
          f"{result['ends_with_stop']}):")
    print(f"      {segment}")
    positions = result["text_input_positions"]
    print(f"  [{label}] text arm input: {result['text_input_len']} ids; the same {len(segment)} ids found at {positions}; "
          f"cache arm stream {result['cache_stream_len']} ids")
    if positions:
        start = positions[0]
        window = result["text_ids"][max(0, start - context):start + len(segment) + context]
        print(f"      text arm ids around it ({context} each side): {window}")
    elif result["equal_except_first_token"]:
        print(f"      the full list is NOT found, but the ids after the first one are, with the stop id; the first id "
              f"differs ({segment[0]} in the cache arm, a no-leading-space piece in the text arm)")
    else:
        print(f"      NOT FOUND; longest matching prefix: {result['first_difference']}")
        print(f"      text arm sender text: {result['sender_text']!r}")
    verdict = "EQUAL" if result["equal"] else ("EQUAL EXCEPT THE FIRST ID" if result["equal_except_first_token"] else "DIFFERENT")
    print(f"  [{label}] RESULT: {verdict}")


def main(argv=None) -> int:
    args = parse_args(argv)
    from run import load_dataset_samples

    samples = load_dataset_samples(args.dataset, "validation", n=args.n)
    all_equal = True
    all_equal_but_first = True
    for model_name in args.models:
        tokenizer, chain_pipe, text_pipe = build_pipelines(model_name)
        stop_id = tokenizer.eos_token_id
        print(f"\n===== {model_name}: stop id {stop_id} ({tokenizer.decode([stop_id])!r}), bos {tokenizer.bos_token_id} =====")
        for index, sample in enumerate(samples):
            print(f"--- question {index}: {sample['question'].rsplit('Question: ', 1)[-1]!r}")
            text = synthetic_turn_text(sample)
            for label, capped_at in (("stopped by itself", 0), (f"capped at {CAP_TOKENS} tokens", CAP_TOKENS)):
                gen_ids = sender_turn_ids(tokenizer, text, capped_at=capped_at, stop_id=stop_id)
                result = check_turn(chain_pipe, text_pipe, sample["question"], gen_ids)
                print_case(label, result, args.context, stop_id)
                all_equal = all_equal and result["equal"]
                all_equal_but_first = all_equal_but_first and (result["equal"] or result["equal_except_first_token"])
    if all_equal:
        print("\nOVERALL: every sender turn and its stop token are the same ids in both arms")
    elif all_equal_but_first:
        print("\nOVERALL: every turn and its stop token match, except the first id of a turn for some tokenizers (see above)")
    else:
        print("\nOVERALL: at least one case differs by more than the first id (see above)")
    return 0 if all_equal_but_first else 1


if __name__ == "__main__":
    sys.exit(main())
