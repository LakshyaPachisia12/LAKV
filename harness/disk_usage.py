"""Read-only disk usage report (tested in tests/test_disk_usage.py). Never deletes or moves anything."""

import os
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

TOP_EXTENSIONS = 4


def scan(path: Path) -> Dict[str, object]:
    """Size in bytes, file count, extension counts and newest modification time of a file or directory tree.

    Symbolic links are not followed. Unreadable entries are skipped and counted.
    """
    total = 0
    files = 0
    skipped = 0
    newest = 0.0
    extensions: Counter = Counter()
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            if current.is_symlink():
                continue
            if current.is_dir():
                with os.scandir(current) as entries:
                    stack.extend(Path(entry.path) for entry in entries)
                continue
            info = current.stat()
        except OSError:
            skipped += 1
            continue
        total += info.st_size
        files += 1
        newest = max(newest, info.st_mtime)
        extensions[current.suffix.lower() or "(none)"] += 1
    return {"bytes": total, "files": files, "skipped": skipped, "newest": newest, "extensions": extensions}


def children_by_size(path: Path) -> List[dict]:
    """Immediate children of `path`, largest first, each with its scan."""
    rows = []
    for child in sorted(path.iterdir()):
        info = scan(child)
        info["name"] = child.name
        info["is_dir"] = child.is_dir()
        rows.append(info)
    rows.sort(key=lambda row: row["bytes"], reverse=True)
    return rows


def largest_files(path: Path, count: int) -> List[dict]:
    """The `count` biggest files under `path`."""
    found = []
    for current, _dirs, names in os.walk(path):
        for name in names:
            full = Path(current) / name
            try:
                found.append({"path": str(full.relative_to(path)), "bytes": full.stat().st_size})
            except OSError:
                continue
    found.sort(key=lambda row: row["bytes"], reverse=True)
    return found[:count]


def describe_contents(extensions: Counter, name: str) -> str:
    """A short guess at what a folder holds, from its file extensions and name."""
    has = lambda ext: extensions.get(ext, 0) > 0
    parts = []
    if has(".pt"):
        parts.append(f"saved KV caches ({extensions['.pt']} .pt files, donor pools)")
    if has(".tgz") or has(".zip") or has(".gz"):
        count = extensions.get(".tgz", 0) + extensions.get(".zip", 0) + extensions.get(".gz", 0)
        parts.append(f"archives ({count})")
    if name.startswith("run_") or has(".json") and name.startswith(("v", "s", "m")):
        parts.append("run results")
    if has(".jsonl"):
        parts.append("per-question logs (.jsonl)")
    if has(".json") and not parts:
        parts.append("result or metadata JSON")
    if has(".md") or has(".txt"):
        parts.append("reports and text logs")
    if has(".py") or has(".sh"):
        parts.append("scripts")
    if has(".safetensors") or has(".bin"):
        parts.append("model weights")
    if not parts:
        parts.append("other")
    return "; ".join(parts)


def top_extensions(extensions: Counter, count: int = TOP_EXTENSIONS) -> str:
    return ", ".join(f"{ext} x{number}" for ext, number in extensions.most_common(count))


def format_size(size_bytes: float) -> str:
    units = [("GB", 1e9), ("MB", 1e6), ("KB", 1e3)]
    for unit, scale in units:
        if size_bytes >= scale:
            return f"{size_bytes / scale:.2f} {unit}"
    return f"{int(size_bytes)} B"


def format_time(timestamp: Optional[float]) -> str:
    if not timestamp:
        return "-"
    return time.strftime("%Y-%m-%d", time.localtime(timestamp))


def render_root(label: str, path: Path, rows: List[dict], biggest: List[dict]) -> List[str]:
    total = sum(row["bytes"] for row in rows)
    lines = [f"## {label}", "", f"`{path}`: {format_size(total)} in {sum(row['files'] for row in rows)} files.", "",
             "| Rank | Name | Size | Files | Share | Newest file | Main file types | What it holds |",
             "|---|---|---|---|---|---|---|---|"]
    for rank, row in enumerate(rows, start=1):
        share = 100.0 * row["bytes"] / total if total else 0.0
        kind = "dir" if row["is_dir"] else "file"
        lines.append(f"| {rank} | `{row['name']}` ({kind}) | {format_size(row['bytes'])} | {row['files']} | {share:.1f}% | "
                     f"{format_time(row['newest'])} | {top_extensions(row['extensions'])} | "
                     f"{describe_contents(row['extensions'], row['name'])} |")
    lines += ["", "Largest single files:", ""]
    for item in biggest:
        lines.append(f"- `{item['path']}`: {format_size(item['bytes'])}")
    lines.append("")
    return lines
