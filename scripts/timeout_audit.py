"""Timeout audit of the RLM delegation arms the reviewers cited (CPU only).

Reviewer fQAF cited zeroed 72% and random 76% timeouts on 50 pairs. Those come from
the paper's appendix "RLM+KV Behavioral Signal" (docs/latex/main_v9.tex), i.e. the
five-channel RLM+KV ladder run results/rlm_kv_check/run_20260916_203322 (rerun
bit-identically as run_20260918_113108). That run has no no-cache arm and only the
old padded wrong arm, so two more files are added, paired by question index:

  none   kv_audit_dropped         results/rlm_kv_check/run_20261010_120819
  wrong  kv_audit_length_matched  LAKV_runs/sendback/s3_rlm_lm.tgz (run_20261117_104104),
                                  questions 0-49 only, skipped questions dropped

"real" is the kv channel of run_20260916_203322 for every pair.

Writes logs/TIMEOUT_AUDIT.md and logs/timeout_audit.json.

  python scripts/timeout_audit.py
"""

import argparse
import json
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from harness.stats import compare_arms, exact_mcnemar_p, paired_counts  # noqa: E402
from harness.timeouts import (  # noqa: E402
    accuracy_two_ways,
    cap_summary,
    finished_indicator,
    outcomes_and_timeouts,
    scored_records,
)

N_QUESTIONS = 50
MAX_TURNS = 10            # RLMKVSession default at the run's commit (fc4fe49), not overridden
ROOT_TURN_CAP = 300       # root_max_new_tokens default
CHILD_CALL_CAP = 200      # child_max_new_tokens default
LADDER_RUN = "results/rlm_kv_check/run_20260916_203322/transcripts.json"
LADDER_RERUN = "results/rlm_kv_check/run_20260918_113108/transcripts.json"
DROPPED_RUN = "results/rlm_kv_check/run_20261010_120819/transcripts.json"
LM_ARCHIVE_DEFAULT = str(REPO.parent.parent / "LAKV_runs" / "sendback" / "s3_rlm_lm.tgz")
LM_MEMBER = "results/rlm_lm/run_20261117_104104/transcripts.json"

# (arm name, source key, channel name)
ARMS = [
    ("real", "ladder", "kv"),
    ("none", "dropped", "kv_audit_dropped"),
    ("wrong (length-matched)", "lm", "kv_audit_length_matched"),
    ("wrong (old padded)", "ladder", "kv_audit_mismatched"),
    ("zeroed", "ladder", "kv_audit_zeroed"),
    ("random", "ladder", "kv_audit_random"),
    ("text relay", "ladder", "text"),
]
TIMEOUT_RATE_PAIRS = [
    ("real", "wrong (old padded)"), ("real", "zeroed"), ("real", "random"),
    ("wrong (old padded)", "zeroed"), ("wrong (old padded)", "random"), ("zeroed", "random"),
    ("real", "none"), ("real", "wrong (length-matched)"),
]


def load_json_file(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_from_archive(archive_path: str, member: str) -> dict:
    with tarfile.open(archive_path, "r:gz") as archive:
        handle = archive.extractfile(member)
        return json.loads(handle.read().decode("utf-8"))


def load_sources(lm_archive: str) -> dict:
    return {
        "ladder": load_json_file(REPO / LADDER_RUN)["records"],
        "rerun": load_json_file(REPO / LADDER_RERUN)["records"],
        "dropped": load_json_file(REPO / DROPPED_RUN)["records"],
        "lm": load_from_archive(lm_archive, LM_MEMBER)["records"],
    }


def rerun_is_identical(sources: dict) -> bool:
    """The reviewer's numbers must reproduce in the bit-identical rerun too."""
    for channel, records in sources["ladder"].items():
        rerun = {r["idx"]: r for r in sources["rerun"][channel]}
        for record in records:
            other = rerun[record["idx"]]
            if record["em"] != other["em"] or record["hit_max_turns"] != other["hit_max_turns"]:
                return False
    return True


def questions_match(sources: dict) -> int:
    """Number of (arm, question) pairs whose question text differs from the real arm's."""
    real = {r["idx"]: r["question"] for r in sources["ladder"]["kv"]}
    n_bad = 0
    for _name, source, channel in ARMS:
        for record in sources[source][channel]:
            if record["idx"] < N_QUESTIONS and record["question"] != real[record["idx"]]:
                n_bad += 1
    return n_bad


def make_token_counter():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

    def count_tokens(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    return count_tokens


def fmt(value, digits=1) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def audit(lm_archive: str) -> dict:
    sources = load_sources(lm_archive)
    count_tokens = make_token_counter()

    arms = {}
    for name, source, channel in ARMS:
        records = scored_records(sources[source][channel], max_idx=N_QUESTIONS)
        outcomes, timeouts = outcomes_and_timeouts(records)
        n_all = sum(1 for r in sources[source][channel] if r["idx"] < N_QUESTIONS)
        arms[name] = {
            "source": source, "channel": channel,
            "n_listed": n_all, "n_scored": len(records),
            "n_timeouts": len(timeouts),
            "timeout_rate": 100.0 * len(timeouts) / len(records),
            "accuracy": accuracy_two_ways(outcomes, timeouts),
            "caps": cap_summary(records, count_tokens, ROOT_TURN_CAP, CHILD_CALL_CAP),
            "_outcomes": outcomes, "_timeouts": timeouts,
        }

    real = arms["real"]
    vs_real = {}
    for name, arm in arms.items():
        if name == "real":
            continue
        vs_real[name] = compare_arms(real["_outcomes"], arm["_outcomes"],
                                     real["_timeouts"], arm["_timeouts"], n_boot=10000, seed=0)

    timeout_rate_tests = []
    for first, second in TIMEOUT_RATE_PAIRS:
        a = finished_indicator(arms[first]["_outcomes"], arms[first]["_timeouts"])
        b = finished_indicator(arms[second]["_outcomes"], arms[second]["_timeouts"])
        counts = paired_counts(a, b)
        timeout_rate_tests.append({
            "pair": [first, second], "n": counts["n"],
            "b_first_finished_only": counts["a_only"], "c_second_finished_only": counts["b_only"],
            "p_exact_mcnemar": exact_mcnemar_p(counts["a_only"], counts["b_only"]),
        })

    for arm in arms.values():
        arm["_outcomes"] = None
        arm["_timeouts"] = sorted(arm["_timeouts"]) if arm["_timeouts"] else []
    return {
        "files": {"ladder": LADDER_RUN, "ladder_rerun": LADDER_RERUN, "dropped": DROPPED_RUN,
                  "lm": f"{lm_archive} :: {LM_MEMBER}"},
        "caps": {"max_turns": MAX_TURNS, "root_turn_tokens": ROOT_TURN_CAP,
                 "child_call_tokens": CHILD_CALL_CAP},
        "rerun_identical": rerun_is_identical(sources),
        "question_text_mismatches": questions_match(sources),
        "arms": arms, "vs_real": vs_real, "timeout_rate_tests": timeout_rate_tests,
    }


def render(result: dict) -> str:
    lines = [
        "# Timeout audit: RLM delegation arms cited by reviewer fQAF",
        "",
        "Generated by `python scripts/timeout_audit.py`. Do not edit by hand.",
        "",
        "## Source",
        "",
        "Reviewer fQAF cited zeroed 72% and random 76% timeouts on 50 pairs. **Found:** they are the",
        "timeout rates of the RLM+KV five-channel ladder, reported in `docs/latex/main_v9.tex`, appendix",
        "\"RLM+KV Behavioral Signal\". A timeout is a session that used all its turns without calling",
        "`final_answer` (`hit_max_turns = True`). Files used:",
        "",
    ]
    for key, path in result["files"].items():
        lines.append(f"- {key}: `{path}`")
    lines += [
        "",
        f"- The rerun reproduces EM and timeouts on every question of every ladder channel: "
        f"{result['rerun_identical']}.",
        f"- Question text differing from the real arm's, over all arms: {result['question_text_mismatches']}.",
        f"- Caps: {result['caps']['max_turns']} turns per session, {result['caps']['root_turn_tokens']} tokens "
        f"per root turn, {result['caps']['child_call_tokens']} tokens per delegated call.",
        "- The \"n=48\" is the length-matched arm: questions 8 and 15 of the first 50 had no donor.",
        "",
        "## Per arm",
        "",
        "Token counts are re-tokenized from saved text (approximate). \"At cap\" = within 2 tokens of the cap.",
        "A longest length above its cap (zeroed, random) is a re-tokenization artifact: degenerate repeated",
        "text (e.g. `aticadeo>aticadeo>...`) re-encodes into more tokens than were generated. Those turns",
        "did hit the cap.",
        "",
        "| Arm | Channel | n | Timeouts (turn budget) | Timeout % | Root turns at token cap | Delegated calls at token cap "
        "| Longest root turn (tokens) | Longest delegated call (tokens) | Acc %, timeouts as wrong | Acc %, timeouts excluded (n) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, arm in result["arms"].items():
        acc = arm["accuracy"]
        caps = arm["caps"]
        lines.append(
            f"| {name} | `{arm['channel']}` | {arm['n_scored']} | {arm['n_timeouts']} | {fmt(arm['timeout_rate'])} | "
            f"{caps['root_turns_at_cap']} | {caps['child_calls_at_cap']} | {caps['longest_root_turn_tokens']} | "
            f"{caps['longest_child_call_tokens']} | {fmt(acc['acc_timeouts_as_wrong'])} | "
            f"{fmt(acc['acc_timeouts_excluded'])} ({acc['n_finished']}) |")

    lines += [
        "",
        "## Accuracy against real, timeouts handled two ways",
        "",
        "b = real right and arm wrong; c = arm right and real wrong. Exact McNemar from (b, c).",
        "CI = paired bootstrap 95% of accuracy(real) - accuracy(arm), points, 10000 resamples, seed 0.",
        "\"Excluded\" drops questions where either arm timed out.",
        "",
        "| Arm | As wrong: n | real % | arm % | b | c | p | CI | Excluded: n | real % | arm % | b | c | p | CI |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, comp in result["vs_real"].items():
        cells = [name]
        for way in ("as_wrong", "excluded"):
            c = comp[way]
            if c["n"] == 0:
                cells += ["0", "n/a", "n/a", "0", "0", "n/a", "n/a"]
                continue
            ci = c["ci"]
            cells += [str(c["n"]), fmt(c["acc_a"]), fmt(c["acc_b"]), str(c["a_only"]), str(c["b_only"]),
                      fmt_p(c["p_exact_mcnemar"]), f"[{fmt(ci['low'])}, {fmt(ci['high'])}]"]
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Timeout rate itself (finished vs timed out), exact McNemar",
        "",
        "This is the test behind the paper's claim that every timeout-rate pair is significant.",
        "b = first arm finished and second timed out; c = the reverse. Uncorrected p-values.",
        "",
        "| First | Second | n | b | c | p |",
        "|---|---|---|---|---|---|",
    ]
    for t in result["timeout_rate_tests"]:
        lines.append(f"| {t['pair'][0]} | {t['pair'][1]} | {t['n']} | {t['b_first_finished_only']} | "
                     f"{t['c_second_finished_only']} | {fmt_p(t['p_exact_mcnemar'])} |")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lm_archive", default=LM_ARCHIVE_DEFAULT)
    parser.add_argument("--out_dir", default="logs")
    args = parser.parse_args()

    result = audit(args.lm_archive)
    out_dir = REPO / args.out_dir
    out_md = out_dir / "TIMEOUT_AUDIT.md"
    out_json = out_dir / "timeout_audit.json"
    for path in (out_md, out_json):
        if path.exists():
            raise SystemExit(f"{path} exists; not overwriting (new files only)")
    out_json.write_text(json.dumps(result, indent=2, default=str))
    out_md.write_text(render(result), encoding="utf-8")
    print(render(result))


if __name__ == "__main__":
    main()
