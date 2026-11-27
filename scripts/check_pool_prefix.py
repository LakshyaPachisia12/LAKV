"""Check, on real weights, that --pool_hop2_only gives the same donors (logs/POOL_DISK_OPTIONS.md, option 1).

Runs 5 chains once and stores them two ways under --donor_pool_dir: normally, and with only the hop-2 cache (hop 1 is
sliced from it). Compares every donor, hop 1 and hop 2, bit for bit, prints the result and the disk saved, then deletes
ONLY the two directories it created (check_prefix_normal and check_prefix_hop2_only). It refuses to start if either
directory already exists. Nothing else under --donor_pool_dir is read or touched.

GPU (run by the user; about 5 chains x 10 s, and about 1 GB of disk for Qwen2.5-7B, a little more for other models):
  python scripts/check_pool_prefix.py --model Qwen/Qwen2.5-7B-Instruct --donor_pool_dir C:/Users/Student5/Projects/LAKV_runs/pool_check
Add --protocol v2 to check the chains the v2 pilots will store (D3 changes the cached tokens).
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from harness.pool_check import delete_created_directories, run_check  # noqa: E402
from lakv.protocol import add_protocol_arguments, describe_switches, switches_from_args  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dataset", default="hotpotqa", choices=["hotpotqa", "2wikimultihopqa"])
    parser.add_argument("--config", default="A_nopass")
    parser.add_argument("--n", type=int, default=5, help="chains to store (default 5)")
    parser.add_argument("--start", type=int, default=0, help="first question index")
    parser.add_argument("--repetition_penalty", type=float, default=None,
                        help="override the pipeline's penalty (default: the pipeline's own)")
    parser.add_argument("--donor_pool_dir", required=True,
                        help="a directory to create the two check pools in (the check creates and deletes only its own two)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--keep", action="store_true", help="do not delete the two directories at the end")
    add_protocol_arguments(parser)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    switches = switches_from_args(args)
    print(describe_switches(switches))

    from lakv.evaluator import Evaluator
    from run import load_dataset_samples, load_model

    model, tokenizer = load_model(args.model, args.device)
    questions = [s["question"] for s in load_dataset_samples(args.dataset, "validation",
                                                              n=args.start + args.n)[args.start:]]
    evaluator = Evaluator(model, tokenizer, device=args.device, switches=switches)

    def make_pipeline(record_pool):
        pipe, _kind = evaluator._build_pipeline(args.config, None, dataset=args.dataset, greedy=True,
                                                record_audit_pool=record_pool)
        if args.repetition_penalty is not None:
            pipe.config.generation_kwargs = dict(pipe.config.generation_kwargs,
                                                 repetition_penalty=args.repetition_penalty)
        return pipe

    result = run_check(make_pipeline, questions, Path(args.donor_pool_dir))
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
    for row in result["rows"]:
        print(f"  hop {row['hop']} {row['key']} len {row['len']:>5} sliced={row['sliced']} bit_equal={row['bit_equal']}")
    verdict = "PASS" if result["all_bit_equal"] and result["n_fallbacks"] == 0 else "FAIL"
    print(f"{verdict}: {result['n_donors_compared']} donors compared, fallbacks {result['n_fallbacks']}; "
          f"disk {result['normal_gb']:.3f} GB -> {result['hop2_only_gb']:.3f} GB, saved {result['saved_gb']:.3f} GB "
          f"({result['saved_fraction']:.1%})")
    if not args.keep:
        print("deleted:", delete_created_directories(result["dirs"]))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
