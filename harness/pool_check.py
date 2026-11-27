"""The prefix check behind scripts/check_pool_prefix.py (tested on a tiny model in tests/test_pool_check.py).

Builds a small chain pool twice from the SAME chains - once stored normally, once with --pool_hop2_only - and compares
every donor, hop 1 and hop 2, bit for bit. Only the two directories it creates are ever deleted.
"""

import shutil
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from lakv.causal_audit import DiskKVAuditPool

NORMAL_NAME = "check_prefix_normal"
SLICED_NAME = "check_prefix_hop2_only"


class TeePool:
    """Hands every add() to several pools, so they all record the very same chains."""

    def __init__(self, *pools):
        self.pools = pools

    def add(self, *args, **kwargs):
        for pool in self.pools:
            pool.add(*args, **kwargs)


def directory_bytes(directory: Path) -> int:
    """Total size of the donor files (.pt) under `directory`."""
    return sum(path.stat().st_size for path in Path(directory).rglob("*.pt"))


def tensors_equal(first, second) -> bool:
    """True when two caches have the same layers and every K and V is bit-for-bit equal (and the same dtype)."""
    if len(first) != len(second):
        return False
    for (key_a, value_a), (key_b, value_b) in zip(first, second):
        if key_a.dtype != key_b.dtype or not torch.equal(key_a, key_b) or not torch.equal(value_a, value_b):
            return False
    return True


def compare_pools(normal: DiskKVAuditPool, sliced: DiskKVAuditPool) -> Dict[str, object]:
    """Compare every donor of both pools: same index entries, and bit-equal tensors for hop 1 and hop 2."""
    rows: List[dict] = []
    all_equal = True
    for agent_idx in sorted(normal._index):
        plain_entries = normal._index[agent_idx]
        short_entries = sliced._index.get(agent_idx, [])
        same_index = ([(e["key"], e["len"], e["order"]) for e in plain_entries]
                      == [(e["key"], e["len"], e["order"]) for e in short_entries])
        all_equal = all_equal and same_index
        for plain_entry, short_entry in zip(plain_entries, short_entries):
            plain_kv, _ = normal.select_length_matched(agent_idx, "none", plain_entry["len"], "cpu", tolerance=0.0)
            short_kv, _ = sliced.select_length_matched(agent_idx, "none", short_entry["len"], "cpu", tolerance=0.0)
            equal = tensors_equal(plain_kv, short_kv)
            all_equal = all_equal and equal
            rows.append({"hop": agent_idx, "key": plain_entry["key"], "len": plain_entry["len"],
                         "sliced": "slice_len" in short_entry, "bit_equal": equal})
    return {"all_bit_equal": all_equal, "n_donors_compared": len(rows), "rows": rows,
            "n_fallbacks": sliced.n_hop2_only_fallbacks}


def disk_saved(normal_bytes: int, sliced_bytes: int) -> Dict[str, float]:
    """Disk saved by the hop2_only pool, in GB and as a fraction of the normal pool."""
    saved = normal_bytes - sliced_bytes
    fraction = saved / normal_bytes if normal_bytes > 0 else 0.0
    return {"normal_gb": normal_bytes / 1e9, "hop2_only_gb": sliced_bytes / 1e9, "saved_gb": saved / 1e9,
            "saved_fraction": fraction}


def prepare_directories(root: Path) -> List[Path]:
    """The two directories to create under `root`; refuses to run if either exists (it would not be ours to delete)."""
    paths = [Path(root) / NORMAL_NAME, Path(root) / SLICED_NAME]
    for path in paths:
        if path.exists():
            raise FileExistsError(f"{path} already exists; this check only uses directories it creates itself")
    return paths


def run_check(make_pipeline, questions: Sequence[str], root: Path) -> Dict[str, object]:
    """Run the chains once into both pools, compare them, and report; leaves the two directories in place.

    make_pipeline(record_pool) must return a chain pipeline that records its relayed caches into `record_pool`."""
    normal_dir, sliced_dir = prepare_directories(root)
    normal = DiskKVAuditPool(normal_dir)
    sliced = DiskKVAuditPool(sliced_dir, hop2_only=True)
    pipe = make_pipeline(TeePool(normal, sliced))
    for question in questions:
        pipe.run(question)
    normal.mark_complete()
    sliced.mark_complete()
    comparison = compare_pools(normal, sliced)
    saving = disk_saved(directory_bytes(normal_dir), directory_bytes(sliced_dir))
    return {"dirs": [str(normal_dir), str(sliced_dir)], "n_chains": len(questions), **comparison, **saving}


def delete_created_directories(paths: Sequence[str]) -> List[str]:
    """Delete exactly the directories this check created (by name), and return the ones deleted."""
    deleted: List[str] = []
    for text in paths:
        path = Path(text)
        if path.name not in (NORMAL_NAME, SLICED_NAME):
            raise ValueError(f"refusing to delete {path}: not a directory created by this check")
        if path.exists():
            shutil.rmtree(path)
            deleted.append(str(path))
    return deleted
