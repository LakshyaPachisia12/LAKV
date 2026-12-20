"""Experiment 1 (RESULTS_LOG R-104): was the failed 97% token-agreement gate bf16 noise? Rerun ONLY the disagreeing questions in fp32.

  python scripts/exp1_fp32_check.py list   [--model qwen25|qwen3_8b|all] [--k 2 3 4]    CPU only: who disagrees, per gate pair
  python scripts/exp1_fp32_check.py run    --model qwen25 --k 4 [--dry_run]           loads the model in fp32 (GPU)
  python scripts/exp1_fp32_check.py report [--model ...] [--k ...]                     summarise a finished run, CPU only

The four gate pairs (joint pass vs the rebuilt-cache arm it should equal; R-094 gate 2):
  fanin_joint_concat    vs merge_concat
  fanin_joint_ra        vs merge_right_aligned
  fanin_joint_ra_nosink4 vs merge_right_aligned_nosink4
  fanin_joint_ctx       vs fanin_text_ids
For every (model, K) the questions whose aggregator tokens differ in at least one pair are the "disagreeing set" (R-104: 4-16 per
pair at K = 4). `run` reruns the eight arms of the four pairs on exactly that set, in fp32, on the SAME saved children, and
writes results to its own folder (results/exp1_fp32/): the original logs are never opened for writing.

Reading rule (written before any run; it is a diagnostic, not a pre-registered test): the failure is "bf16 near-ties" if, in fp32,
at least 90% of the previously disagreeing (question, pair) cases agree token for token, AND the projected agreement of every pair
(200 minus the cases still disagreeing, over 200) is at least 97%. If fewer than 90% become identical the failure is NOT explained by
bf16 and a real difference between the joint path and the rebuilt caches (mask, positions, cache construction) remains to be found.
The projection assumes the questions that agreed in bf16 also agree in fp32, which is not rerun here.

MEMORY: a 7-8B model in fp32 needs about 30-32 GB of weights. That does NOT fit an RTX 4090 (24 GB). `run` refuses to start when the
weights exceed the GPU, unless --max_gpu_gib is given (accelerate offload to CPU: very slow, untested with this pipeline's attention
hooks). The intended place is a 48 GB+ GPU (Modal L40S / A100); the script needs the repo and the saved children logs there.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "search"))

MODELS = {"qwen25": "Qwen/Qwen2.5-7B-Instruct", "qwen3_8b": "Qwen/Qwen3-8B"}
PAIRS: Tuple[Tuple[str, str], ...] = (("fanin_joint_concat", "merge_concat"),
                                      ("fanin_joint_ra", "merge_right_aligned"),
                                      ("fanin_joint_ra_nosink4", "merge_right_aligned_nosink4"),
                                      ("fanin_joint_ctx", "fanin_text_ids"))
QID_RANGE = range(0, 200)
GATE = 0.97
FIXED_SHARE = 0.90
DEFAULT_OUT = ROOT / "results" / "exp1_fp32"


def all_arms() -> List[str]:
    return [arm for pair in PAIRS for arm in pair]


def aggregator_tokens(path: Path, qids=QID_RANGE) -> Dict[int, list]:
    """{qid: the aggregator's generated token ids} for the scored rows of one arm's log; the last row of a question wins."""
    out: Dict[int, list] = {}
    if not Path(path).exists():
        return out
    wanted = set(qids)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("qid") in wanted and row.get("skip_reason") is None and row.get("agents"):
                out[row["qid"]] = row["agents"][-1]["gen_ids"]
    return out


def arm_log(root, model_name: str, k: int, arm: str, settings: Optional[dict] = None) -> Path:
    """The log of one arm under `root` (a worktree, or the fp32 output folder)."""
    from harness.condition_plan import make_plan
    from harness.condition_runner import condition_log_path
    return condition_log_path(make_plan(arm_params(model_name, arm, k, settings)), 0, Path(root) / "logs" / "run_condition")


def disagreeing(root, model_name: str, k: int, settings: Optional[dict] = None) -> Dict[str, List[int]]:
    """{ "joint_arm vs rebuilt_arm": [qids whose aggregator tokens differ] } from the logs under `root` (CPU only)."""
    result = {}
    for joint, rebuilt in PAIRS:
        a = aggregator_tokens(arm_log(root, model_name, k, joint, settings))
        b = aggregator_tokens(arm_log(root, model_name, k, rebuilt, settings))
        shared = sorted(set(a) & set(b))
        result[f"{joint} vs {rebuilt}"] = [q for q in shared if a[q] != b[q]]
    return result


def disagreeing_set(per_pair: Dict[str, List[int]]) -> List[int]:
    return sorted({q for qids in per_pair.values() for q in qids})


def arm_params(model_name: str, arm: str, k: int, settings: Optional[dict] = None) -> dict:
    """The params the matrix gives this arm (scripts/run_matrix.py::run_cell): the frozen cache settings, plus n_children."""
    if settings is None:
        from hp_common import load_frozen
        settings = {key: v for key, v in load_frozen(model_name, "cache").items() if not key.startswith("_")}
    params = {"model": model_name, "dataset": "hotpotqa", "layout": "fanin", "relay": "cache", "arm": arm, **settings}
    if k != 2:
        params["n_children"] = k
    return params


def prepare_children(src_root, out_root, model_name: str, k: int, qids: Sequence[int],
                     settings: Optional[dict] = None) -> int:
    """Copy the real-arm rows of `qids` (the saved children) into the output root's log, so the arms read the same children as
    the original run. Rows already there are kept. Returns the number of rows in the destination afterwards."""
    from harness.condition_plan import make_plan
    from harness.condition_runner import condition_log_path
    plan = make_plan(arm_params(model_name, "real", k, settings))
    src = condition_log_path(plan, 0, Path(src_root) / "logs" / "run_condition")
    dst = condition_log_path(plan, 0, Path(out_root) / "logs" / "run_condition")
    dst.parent.mkdir(parents=True, exist_ok=True)
    have = set()
    if dst.exists():
        have = {json.loads(line)["qid"] for line in open(dst, encoding="utf-8") if line.strip()}
    wanted = set(qids) - have
    with open(src, encoding="utf-8") as reader, open(dst, "a", encoding="utf-8") as writer:
        for line in reader:
            if line.strip() and json.loads(line)["qid"] in wanted:
                writer.write(line if line.endswith("\n") else line + "\n")
                wanted.discard(json.loads(line)["qid"])
    if wanted:
        raise RuntimeError(f"the saved real arm {src} has no row for questions {sorted(wanted)[:5]}")
    return len(have | set(qids))


def run_arms(context, model_name: str, k: int, arms: Sequence[str], qids: Sequence[int],
             settings: Optional[dict] = None) -> None:
    """Run each arm on `qids` with the given context (whose log_root is the OUTPUT folder). Skips questions already logged."""
    from harness.condition_plan import make_plan
    from harness.condition_runner import condition_log_path
    from harness.fanin_runner import run_fanin_plan
    for arm in arms:
        params = arm_params(model_name, arm, k, settings)
        plan = make_plan(params)
        done = set(aggregator_tokens(condition_log_path(plan, 0, context.log_root), qids))
        todo = [q for q in qids if q not in done]
        print(f"  {arm:<30} {len(done)} done, {len(todo)} to run", flush=True)
        if todo:
            run_fanin_plan(plan, params, todo, 0, context)


def pair_report(out_root, model_name: str, k: int, per_pair: Dict[str, List[int]], settings: Optional[dict] = None) -> List[dict]:
    """Per pair: of the questions that disagreed in bf16, how many agree in fp32, and the projected agreement over 200."""
    rows = []
    for joint, rebuilt in PAIRS:
        key = f"{joint} vs {rebuilt}"
        qids = per_pair[key]
        a = aggregator_tokens(arm_log(out_root, model_name, k, joint, settings), qids)
        b = aggregator_tokens(arm_log(out_root, model_name, k, rebuilt, settings), qids)
        compared = sorted(set(a) & set(b))
        agree = sum(a[q] == b[q] for q in compared)
        still = len(compared) - agree
        n_total = len(QID_RANGE)
        rows.append({"pair": key, "bf16_disagree": len(qids), "fp32_compared": len(compared), "fp32_agree": agree,
                     "fp32_still_disagree": still, "complete": len(compared) == len(qids),
                     "fixed_share": agree / len(compared) if compared else None,
                     "projected_agreement": (n_total - still - (len(qids) - len(compared))) / n_total})
    return rows


def verdict(rows: List[dict]) -> str:
    """The reading rule in the module docstring, applied to the pair rows of one or more cells."""
    if not rows or any(not r["complete"] for r in rows):
        return "incomplete"
    cases = sum(r["fp32_compared"] for r in rows)
    fixed = sum(r["fp32_agree"] for r in rows)
    if cases == 0:
        return "no disagreements to explain"
    if fixed / cases >= FIXED_SHARE and all(r["projected_agreement"] >= GATE for r in rows):
        return "bf16 near-ties"
    return "NOT explained by bf16"


def load_fp32(model_name: str, max_gpu_gib: Optional[float] = None):
    """The model in float32 on the GPU. Refuses (instead of running out of memory) if the weights do not fit."""
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from harness.condition_runner import check_rope_type
    config = AutoConfig.from_pretrained(model_name)
    check_rope_type(config)
    with init_empty_weights():
        shell = AutoModelForCausalLM.from_config(config)
    weights_gib = sum(p.numel() for p in shell.parameters()) * 4 / 2 ** 30
    total_gib = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    print(f"fp32 weights {weights_gib:.1f} GiB; GPU {total_gib:.1f} GiB", flush=True)
    kwargs = {"torch_dtype": torch.float32, "attn_implementation": "sdpa", "trust_remote_code": False}
    if max_gpu_gib is None:
        if weights_gib > total_gib - 4:
            raise SystemExit(f"fp32 weights ({weights_gib:.1f} GiB) do not fit this GPU ({total_gib:.1f} GiB). Run on a 48 GB+ GPU, "
                             f"or pass --max_gpu_gib N to offload the rest to the CPU (very slow; not tested with the pipeline's hooks).")
        kwargs["device_map"] = "cuda"
    else:
        kwargs["device_map"] = "auto"
        kwargs["max_memory"] = {0: f"{max_gpu_gib}GiB", "cpu": "96GiB"}
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    return model, tokenizer


def models_from(arg: str) -> Dict[str, str]:
    return MODELS if arg == "all" else {arg: MODELS[arg]}


def print_list(src_root, models: Dict[str, str], ks: Sequence[int]) -> Dict[Tuple[str, int], Dict[str, List[int]]]:
    found = {}
    for short, name in models.items():
        for k in ks:
            per_pair = disagreeing(src_root, name, k)
            found[(short, k)] = per_pair
            print(f"\n== {short} K={k}: {len(disagreeing_set(per_pair))} questions in the disagreeing set")
            for key, qids in per_pair.items():
                print(f"  {key:<62} {len(qids):>3}  {qids}")
    return found


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("list", "run", "report"))
    ap.add_argument("--model", default="all", choices=("all", *MODELS))
    ap.add_argument("--k", type=int, nargs="+", default=[4])
    ap.add_argument("--src_root", default=str(ROOT), help="worktree holding the original logs (read only)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="where the fp32 logs and summary go (never the original logs)")
    ap.add_argument("--max_gpu_gib", type=float, default=None)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args(argv)
    out_root = Path(args.out)
    if out_root.resolve() == Path(args.src_root).resolve():
        raise SystemExit("--out must not be the folder that holds the original logs")
    models = models_from(args.model)
    found = print_list(args.src_root, models, args.k)
    if args.command == "list":
        return 0
    summary = {}
    for short, name in models.items():
        cells = [(k, found[(short, k)]) for k in args.k if disagreeing_set(found[(short, k)])]
        if args.command == "run" and cells and not args.dry_run:
            from harness.condition_runner import RunContext, enable_deterministic
            from harness.fanin_runner import load_fanin_data
            enable_deterministic()
            model, tokenizer = load_fp32(name, args.max_gpu_gib)
            context = RunContext(model=model, tokenizer=tokenizer, data=load_fanin_data("hotpotqa"), device="cuda",
                                 log_root=out_root / "logs" / "run_condition", pool_root=out_root / "pools")
        for k, per_pair in cells:
            qids = disagreeing_set(per_pair)
            if args.command == "run":
                print(f"\n-- {short} K={k}: {len(qids)} questions x {len(all_arms())} arms in fp32{' (dry run)' if args.dry_run else ''}")
                if args.dry_run:
                    continue
                prepare_children(args.src_root, out_root, name, k, qids)
                run_arms(context, name, k, all_arms(), qids)
            rows = pair_report(out_root, name, k, per_pair)
            summary[f"{short}_k{k}"] = {"rows": rows, "verdict": verdict(rows)}
            print(f"\n{short} K={k}: {summary[f'{short}_k{k}']['verdict']}")
            for r in rows:
                share = "n/a" if r["fixed_share"] is None else f"{100 * r['fixed_share']:.0f}%"
                print(f"  {r['pair']:<62} bf16 differ {r['bf16_disagree']:>2} -> fp32 agree {r['fp32_agree']:>2}/{r['fp32_compared']:<2} ({share}), "
                      f"projected agreement {100 * r['projected_agreement']:.1f}%")
    if args.command == "report" or not args.dry_run:
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
