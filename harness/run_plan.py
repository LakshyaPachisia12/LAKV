"""Helpers for scripts/make_gpu_run_plan.py (tested in tests/test_run_plan.py). CPU only."""

import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Sequence


def mean_of(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def scaled_seconds(base_seconds: float, arm_latency: float, reference_latency: float) -> float:
    """base_seconds scaled by the ratio of two saved latencies (arm vs the arm used as the base)."""
    return base_seconds * arm_latency / reference_latency


def arm_seconds_per_question(real_seconds: float, saved_latencies: Dict[str, float]) -> Dict[str, float]:
    """Seconds per question for real, none and wrong: real as measured, the others scaled by the saved ratios."""
    reference = saved_latencies["real"]
    return {arm: scaled_seconds(real_seconds, saved_latencies[arm], reference) for arm in ("real", "none", "wrong")}


def rerun_total_seconds(per_question: Dict[str, float], n_questions: int, pool_size: int) -> Dict[str, float]:
    """Seconds for the three arms plus the donor pre-pass (one real-chain run per donor)."""
    arms = n_questions * sum(per_question.values())
    prepass = pool_size * per_question["real"]
    return {"arms": arms, "donor_prepass": prepass, "total": arms + prepass}


def eot_total_seconds(real_seconds: float, n_questions: int) -> float:
    """Two arms per question, each a full chain; the extra single-token forwards are negligible."""
    return n_questions * 2 * real_seconds


def format_duration(seconds: float) -> str:
    minutes = seconds / 60.0
    if minutes < 90:
        return f"{minutes:.0f} min"
    return f"{seconds / 3600.0:.2f} h"


def changed_files(repo: Path, base_commit: str, paths: Sequence[str]) -> List[str]:
    """Files under `paths` that differ between base_commit and HEAD (git diff --name-only)."""
    out = subprocess.run(["git", "diff", "--name-only", base_commit, "HEAD", "--", *paths], cwd=repo,
                         capture_output=True, text=True, check=True)
    return [line for line in out.stdout.splitlines() if line.strip()]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def free_disk_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def directory_size_mb(path: Path) -> float:
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total / 1e6


def command_line(parts: Sequence[str]) -> str:
    """One shell line from its parts (no quoting needed: no part contains a space)."""
    for part in parts:
        if " " in part:
            raise ValueError(f"part contains a space: {part!r}")
    return " ".join(parts)
