"""B1 stream check on the real tokenizers (no weights, CPU): is decode-then-encode of the relayed stream the identity?

For N HotpotQA questions and each of Qwen2.5-7B-Instruct and Mistral-7B-Instruct-v0.3 (tokenizers from the local HF cache only),
builds the stream the Finalizer is handed (Reasoner turn and Verifier turn, synthetic, natural stop or capped), decodes it with
special tokens kept, encodes it again, and prints the lengths and the first position where the ids differ. See
harness/b1_stream_check.py and logs/B1_DESIGN.md.

  CUDA_VISIBLE_DEVICES= python scripts/check_b1_streams.py
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from harness.b1_stream_check import check_stream, synthetic_stream  # noqa: E402
from harness.relay_scripts import stub_model  # noqa: E402
from lakv.evaluator import Evaluator  # noqa: E402
from lakv.protocol import ProtocolSwitches  # noqa: E402

MODELS = ["Qwen/Qwen2.5-7B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3"]
SWITCHES = ProtocolSwitches(fix_d3=True, fix_d1_hop0=True, fix_d1_receivers=True, fix_d4=True, b1=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--dataset", default="hotpotqa", choices=["hotpotqa", "2wikimultihopqa"])
    parser.add_argument("--models", nargs="+", default=MODELS)
    return parser.parse_args(argv)


def build_chain_pipeline(model_name: str):
    """(tokenizer, chain pipeline) on a stub model: prompts only, no weights."""
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    layers = AutoConfig.from_pretrained(model_name, local_files_only=True).num_hidden_layers
    eos = GenerationConfig.from_pretrained(model_name, local_files_only=True).eos_token_id
    evaluator = Evaluator(stub_model(layers, eos), tokenizer, device="cpu", switches=SWITCHES)
    chain_pipe, _kind = evaluator._build_pipeline("A_nopass", None, dataset="hotpotqa", greedy=True)
    return tokenizer, chain_pipe


def turn_texts(sample: dict):
    """A Reasoner turn and a Verifier turn that read like the real ones."""
    return [f"The supporting sentences are in the passages above. Draft answer: {sample['answer']}.",
            f"I checked the draft against the passages and it holds. Verified answer: {sample['answer']}."]


def main(argv=None) -> int:
    args = parse_args(argv)
    from run import load_dataset_samples

    samples = load_dataset_samples(args.dataset, "validation", n=args.n)
    n_cases = 0
    n_identical = 0
    for model_name in args.models:
        tokenizer, chain_pipe = build_chain_pipeline(model_name)
        print(f"\n===== {model_name}: stop id {tokenizer.eos_token_id}, bos {tokenizer.bos_token_id} =====")
        for index, sample in enumerate(samples):
            for capped in (False, True):
                stream = synthetic_stream(chain_pipe, sample["question"], turn_texts(sample), capped)
                report = check_stream(tokenizer, stream)
                label = "capped" if capped else "natural stop"
                print(f"  q{index} {label}: stream {report['cache_len']} ids -> re-encoded {report['text_len']} ids "
                      f"(difference {report['length_difference']:+d}); identical: {report['identical']}")
                if not report["identical"]:
                    at = report["first_difference"]["at"]
                    print(f"      first difference at {at}: stream {report['stream'][at:at + 4]} vs "
                          f"re-encoded {report['again'][at:at + 4]}")
                n_cases += 1
                n_identical += int(report["identical"])
    print(f"\nOVERALL: {n_identical} of {n_cases} streams come back identical after decode and encode")
    return 0


if __name__ == "__main__":
    sys.exit(main())
