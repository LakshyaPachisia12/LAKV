"""Timeout-rate McNemar tests with Holm correction (CPU only).

Same RLM delegation data as logs/TIMEOUT_AUDIT.md (loaded with scripts/timeout_audit.py's
own loaders). The outcome per question is "timed out" (1) or "finished" (0). Appends a
new section to the end of logs/TIMEOUT_AUDIT.md; refuses if the section is already there.

  python scripts/timeout_holm.py
"""

import argparse
import sys
from pathlib import Path
from typing import List

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from harness.timeouts import (  # noqa: E402
    outcomes_and_timeouts,
    scored_records,
    timeout_indicator,
    timeout_pair_tests,
)

HEADING = "## Timeout rate with Holm correction (family of 8 tests)"
PAIRS = [
    ("none", "real"),
    ("wrong (length-matched)", "real"),
    ("wrong (old padded)", "real"),
    ("zeroed", "real"),
    ("random", "real"),
    ("zeroed", "random"),
    ("zeroed", "wrong (old padded)"),
    ("random", "wrong (old padded)"),
]


def build_indicators(timeout_audit_module, lm_archive: str) -> dict:
    sources = timeout_audit_module.load_sources(lm_archive)
    indicators = {}
    for name, source, channel in timeout_audit_module.ARMS:
        records = scored_records(sources[source][channel], max_idx=timeout_audit_module.N_QUESTIONS)
        outcomes, timeouts = outcomes_and_timeouts(records)
        indicators[name] = timeout_indicator(outcomes, timeouts)
    return indicators


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def render(results: List[dict]) -> str:
    lines = [
        "",
        HEADING,
        "",
        "Appended by `python scripts/timeout_holm.py`. Outcome per question: timed out (1) or finished (0).",
        "b = first arm timed out and second finished; c = the reverse. Exact McNemar from (b, c) via",
        "`harness/stats.py`; Holm step-down over all 8 tests below. Pairs with the length-matched arm use",
        "only its 48 questions. Same files as the sections above.",
        "",
        "| First | Second | n | Timeout % first | Timeout % second | b | c | p | Holm p | Significant after Holm (0.05) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['first']} | {r['second']} | {r['n']} | {r['timeout_rate_first']:.1f} | "
            f"{r['timeout_rate_second']:.1f} | {r['b']} | {r['c']} | {fmt_p(r['p'])} | {fmt_p(r['p_holm'])} | "
            f"{'yes' if r['p_holm'] < 0.05 else 'no'} |")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audit_file", default="logs/TIMEOUT_AUDIT.md")
    args = parser.parse_args()

    import timeout_audit
    indicators = build_indicators(timeout_audit, timeout_audit.LM_ARCHIVE_DEFAULT)
    results = timeout_pair_tests(indicators, PAIRS)
    section = render(results)

    path = REPO / args.audit_file
    existing = path.read_text(encoding="utf-8")
    if HEADING in existing:
        raise SystemExit("section already present; not appending twice")
    with open(path, "a", encoding="utf-8") as f:
        f.write(section)
    print(section)


if __name__ == "__main__":
    main()
