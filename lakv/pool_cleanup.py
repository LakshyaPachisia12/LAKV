"""Deleting a donor pool directory, with the checks that make it safe (--delete_pool_after_cell).

Only a directory that this run built is ever passed here (the evaluator remembers them); this module adds a second layer:
the directory must be a length-matched pool (named `length_matched`, holding an index.json) before anything is removed.
"""

import shutil
from pathlib import Path

POOL_DIR_NAME = "length_matched"
INDEX_NAME = "index.json"


def directory_size_bytes(directory: Path) -> int:
    """Total size of every file under `directory`."""
    return sum(path.stat().st_size for path in Path(directory).rglob("*") if path.is_file())


def delete_pool_directory(directory: Path) -> int:
    """Delete a length-matched pool directory and return the bytes freed.

    Refuses (ValueError, nothing deleted) unless `directory` exists, is named `length_matched` and holds an index.json.
    The directory that held it (`<pool key>`) is removed too if that leaves it empty; nothing above it is touched."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"refusing to delete {directory}: it is not a directory")
    if directory.name != POOL_DIR_NAME or not (directory / INDEX_NAME).exists():
        raise ValueError(f"refusing to delete {directory}: it is not a length-matched pool directory")
    freed = directory_size_bytes(directory)
    shutil.rmtree(directory)
    parent = directory.parent
    if parent.is_dir() and not any(parent.iterdir()):
        parent.rmdir()
    return freed
