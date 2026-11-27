"""Count the generated turns that hit the 512-token cap in a finished run directory (read-only; CPU; no weights).

  python scripts/count_capped_hops.py results/v13_n300
  python scripts/count_capped_hops.py results/rep_penalty_h2/run_<timestamp> --configs A_nopass A_nopass_audit_dropped

Per arm: how many turns hit the cap, and how many questions have at least one capped turn. The saved results do not record
whether a turn hit the cap; the script says how it infers it (re-tokenizing the saved text, see harness/capped_hops.py) and
says so plainly if it cannot (no tokenizer in the local cache, or a cell that saved no turn texts). Needs only the tokenizer
files of the model named in the run's metadata (or --model), from the local HF cache.
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from harness.capped_hops import count_run, format_report  # noqa: E402
from harness.compare_runs import load_results  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="a finished run directory (experiment_results.json)")
    parser.add_argument("--model", default=None, help="tokenizer to count with (default: the model in the run's metadata)")
    parser.add_argument("--cap", type=int, default=512, help="the generation cap in tokens (default 512)")
    parser.add_argument("--margin", type=int, default=8, help="turns this many tokens below the cap are 'near the cap'")
    parser.add_argument("--configs", nargs="+", default=None, help="only these configs (default: every cell with turn texts)")
    parser.add_argument("--allow_partial", action="store_true", help="read the partial file of an unfinished run")
    parser.add_argument("--output", type=Path, default=None, help="also write the counts as JSON to this file")
    return parser.parse_args(argv)


def run_model_name(run_dir: Path) -> str:
    """The model named in the run's metadata, or an empty string when the file does not say."""
    path = Path(run_dir) / "experiment_results.json"
    if not path.exists():
        return ""
    metadata = json.loads(path.read_text(encoding="utf-8")).get("_run_metadata", {})
    return str(metadata.get("model") or "")


def load_token_counter(model_name: str):
    """A function text -> number of tokens, from the locally cached tokenizer. Raises if it is not available."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)

    def count_tokens(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    return count_tokens


def main(argv=None) -> int:
    args = parse_args(argv)
    model_name = args.model or run_model_name(args.run_dir)
    if not model_name:
        print("CANNOT COUNT: the run's metadata does not name a model; pass --model.")
        return 2
    try:
        count_tokens = load_token_counter(model_name)
    except Exception as error:
        print(f"CANNOT COUNT: the tokenizer of {model_name} is not in the local cache ({type(error).__name__}). The saved "
              f"results hold decoded text only, so without a tokenizer the number of capped turns cannot be known.")
        return 2
    results = load_results(args.run_dir, args.allow_partial)
    report = count_run(results, count_tokens, args.cap, args.margin, args.configs)
    print(f"run: {args.run_dir}  (tokenizer: {model_name}, cap {args.cap})\n")
    print(format_report(report, args.cap, args.margin, model_name))
    if args.output is not None:
        args.output.write_text(json.dumps({"run_dir": str(args.run_dir), "model": model_name, "cap": args.cap,
                                           "margin": args.margin, "counts": report}, indent=2), encoding="utf-8")
        print(f"\nwritten: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
