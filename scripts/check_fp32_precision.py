"""Does fp32 on this machine really run in fp32, or in TF32? (Task 6 of the arm-parity audit.)

Reading torch.backends flags says what PyTorch was TOLD to do. This script measures what the hardware
does: it multiplies random fp32 matrices, and runs fp32 scaled-dot-product attention, then compares each
result with a float64 reference. TF32 keeps a 10-bit mantissa, so TF32 matmuls show a relative error around
1e-4 to 1e-3. True fp32 shows about 1e-6 to 1e-5. The threshold below is a heuristic; the numbers are printed.

No model weights; about a second of GPU time.

  python scripts/check_fp32_precision.py                 # GPU (run by the user, not while another job uses it)
  python scripts/check_fp32_precision.py --device cpu    # CPU: always true fp32
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as functional

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from harness.arm_parity_rlm import precision_flags  # noqa: E402

TF32_ERROR_THRESHOLD = 5e-5   # relative error above this looks like a 10-bit-mantissa (TF32) computation
MATMUL_SIZE = 1024
ATTENTION_SHAPE = (1, 8, 512, 64)


def relative_error(result: torch.Tensor, reference: torch.Tensor) -> float:
    """||result - reference|| / ||reference||, computed in float64."""
    difference = (result.double() - reference.double()).norm()
    return float(difference / reference.double().norm())


def classify(error: float, threshold: float = TF32_ERROR_THRESHOLD) -> str:
    if error > threshold:
        return "TF32-like precision"
    return "true fp32"


def check_matmul(device: str, seed: int = 0) -> dict:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn(MATMUL_SIZE, MATMUL_SIZE, generator=generator).to(device)
    b = torch.randn(MATMUL_SIZE, MATMUL_SIZE, generator=generator).to(device)
    result = a @ b
    reference = a.double() @ b.double()
    error = relative_error(result, reference)
    return {"relative_error": error, "verdict": classify(error)}


def check_attention(device: str, seed: int = 0) -> dict:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    q, k, v = (torch.randn(*ATTENTION_SHAPE, generator=generator).to(device) for _ in range(3))
    result = functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    reference = functional.scaled_dot_product_attention(q.double(), k.double(), v.double(), is_causal=True)
    error = relative_error(result, reference)
    return {"relative_error": error, "verdict": classify(error)}


def run_check(device: str) -> dict:
    return {"device": device, "torch": torch.__version__, "flags": precision_flags(torch),
            "matmul_fp32": check_matmul(device), "sdpa_fp32": check_attention(device),
            "threshold": TF32_ERROR_THRESHOLD}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    print(json.dumps(run_check(args.device), indent=2, default=str))


if __name__ == "__main__":
    main()
