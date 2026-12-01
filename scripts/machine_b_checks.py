"""Small checks that scripts/setup_machine_b.ps1 calls. Each subcommand prints one line and exits 0 (pass) or 1 (fail).

  python scripts/machine_b_checks.py cuda
  python scripts/machine_b_checks.py hf_login
  python scripts/machine_b_checks.py download --model Qwen/Qwen3-4B
  python scripts/machine_b_checks.py a1_verdict --dir logs/a1_machine_b/Qwen3-4B
  python scripts/machine_b_checks.py smoke_rows --cell chain_qwen3_4b_hotpot

They never start a run. download and hf_login use the network; cuda needs torch.
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")

# The Mistral repository holds its weights twice (consolidated.safetensors and model-*.safetensors); only the second is
# read by transformers. Taken from the repository layout as remembered, so the download step checks that the model loads.
IGNORED_FILES = ["consolidated*", "*.pth", "*.bin", "*.gguf", "original/*"]
ANSWER_AGREEMENT_THRESHOLD = 0.95   # the pre-registered one (logs/ARM_PARITY.md); reported, not part of the gate
SMOKE_QUESTIONS = 5


def newest_summary(folder):
    """The summary.json of the newest a1v2_* run folder under `folder`, or None."""
    paths = glob.glob(os.path.join(folder, "a1v2_*", "summary.json"))
    if not paths:
        return None
    return max(paths, key=os.path.getmtime)


def verdict_message(summary):
    """(passed, text) from an A1 v2 summary. Passing is the gate verdict only; answer agreement is reported."""
    verdict = summary["verdict"]
    agreement = verdict["answer_agreement"]["parsed_agreement"]
    shown = "n/a" if agreement is None else f"{agreement:.2f}"
    text = f"gate {'PASSED' if verdict['passed'] else 'FAILED'}; answer agreement {shown}"
    if verdict["failures"]:
        text += "; failures: " + "; ".join(verdict["failures"])
    if agreement is not None and agreement < ANSWER_AGREEMENT_THRESHOLD:
        text += (f". Agreement is below the pre-registered {ANSWER_AGREEMENT_THRESHOLD}: record it in logs/ARM_PARITY.md as "
                 "a failed criterion (see section 8 there for the Qwen2.5 bf16 precedent)")
    return verdict["passed"], text


def arm_file_name(arm):
    return arm.replace("@", "_") + ".jsonl"


def count_rows(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def smoke_report(matrix, cell_id, smoke_root, n):
    """(ok, text): every arm of the cell has n rows in smoke_root/<cell>/."""
    cell = next((c for c in matrix["cells"] if c["id"] == cell_id), None)
    if cell is None:
        return False, f"cell {cell_id} is not in the matrix"
    problems = []
    for arm in cell["arms"]:
        rows = count_rows(os.path.join(smoke_root, cell_id, arm_file_name(arm)))
        if rows != n:
            problems.append(f"{arm}: {rows} rows (want {n})")
    if problems:
        return False, "; ".join(problems)
    return True, f"{len(cell['arms'])} arms, {n} questions each"


def folder_size_gb(folder):
    total = 0
    for base, _dirs, files in os.walk(folder):
        for name in files:
            total += os.path.getsize(os.path.join(base, name))
    return total / 1e9


# ── subcommands ─────────────────────────────────────────────────────────────────────────────────────────────────

def command_cuda(_args):
    import torch
    if not torch.cuda.is_available():
        print("torch cannot see a CUDA GPU")
        return False
    properties = torch.cuda.get_device_properties(0)
    print(f"{properties.name}, {properties.total_memory / 1e9:.1f} GB (put the name in configs/matrix.yaml and "
          f"MACHINE_SPEED of scripts/estimate_hours.py)")
    return True


def command_hf_login(_args):
    from huggingface_hub import whoami
    try:
        whoami()
    except Exception as error:
        print(f"not logged in to Hugging Face ({type(error).__name__}). Run: hf auth login (or huggingface-cli login), and "
              "accept the Mistral-7B-Instruct-v0.3 licence on its model page")
        return False
    print("logged in to Hugging Face (Mistral's licence still has to be accepted on its page)")
    return True


def command_download(args):
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer
    folder = snapshot_download(args.model, ignore_patterns=IGNORED_FILES)
    AutoConfig.from_pretrained(args.model, local_files_only=True)
    AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    print(f"{args.model}: {folder_size_gb(folder):.1f} GB on disk, config and tokenizer load")
    return True


def command_a1_verdict(args):
    path = newest_summary(args.dir)
    if path is None:
        print(f"no a1v2_*/summary.json under {args.dir}: the run did not finish")
        return False
    with open(path) as f:
        passed, text = verdict_message(json.load(f))
    print(text)
    return passed


def command_smoke_rows(args):
    import yaml
    with open(os.path.join(ROOT, "configs", "matrix.yaml")) as f:
        matrix = yaml.safe_load(f)
    ok, text = smoke_report(matrix, args.cell, os.path.join(ROOT, "results", "matrix_smoke"), args.n)
    print(text)
    return ok


def build_parser():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("cuda")
    sub.add_parser("hf_login")
    download = sub.add_parser("download")
    download.add_argument("--model", required=True)
    a1 = sub.add_parser("a1_verdict")
    a1.add_argument("--dir", required=True)
    smoke = sub.add_parser("smoke_rows")
    smoke.add_argument("--cell", required=True)
    smoke.add_argument("--n", type=int, default=SMOKE_QUESTIONS)
    return parser


COMMANDS = {"cuda": command_cuda, "hf_login": command_hf_login,
            "download": command_download, "a1_verdict": command_a1_verdict, "smoke_rows": command_smoke_rows}


def main(argv=None):
    args = build_parser().parse_args(argv)
    ok = COMMANDS[args.command](args)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
