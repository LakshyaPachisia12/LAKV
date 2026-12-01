"""Deterministic algorithms for every matrix run, with the settings of scripts/rlm_repl_kv_check.py.

enable_deterministic() is called by run_on_real_harness (every layout) and set early in scripts/run_matrix.py. Every log row
records determinism_settings(), which reads the state that is actually in force, not what was asked for.

The cuBLAS workspace variable only works if it is set before the first CUDA operation. run_matrix.py sets it before it imports
torch; enable_deterministic() sets it too, but if a CUDA context already exists the row will show the variable and the
caller cannot tell whether it took effect. warn_only=True: an operation with no deterministic kernel prints a warning
instead of stopping the run.
"""

import os

import torch

CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def enable_deterministic() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE_CONFIG)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def determinism_settings() -> dict:
    """The deterministic-mode state in this process, for the log."""
    return {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
