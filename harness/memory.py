"""Back-of-envelope GPU memory estimate for the A1 scripts (tested in tests/test_memory.py).

Arithmetic only, from the model config. Assumes a Qwen2-style decoder (q/k/v biases,
SwiGLU MLP, RMSNorm); for other architectures the parameter count is approximate.
"""

from typing import Dict

GB = 1e9


def qwen2_param_count(hidden: int, layers: int, heads: int, kv_heads: int, intermediate: int,
                      vocab: int, tied_embeddings: bool) -> int:
    head_dim = hidden // heads
    kv_dim = kv_heads * head_dim
    attention = hidden * hidden + hidden          # q_proj + bias
    attention += 2 * (hidden * kv_dim + kv_dim)   # k_proj, v_proj + biases
    attention += hidden * hidden                  # o_proj
    mlp = 3 * hidden * intermediate               # gate, up, down
    norms = 2 * hidden
    total = vocab * hidden + layers * (attention + mlp + norms) + hidden
    if not tied_embeddings:
        total += vocab * hidden
    return total


def kv_bytes_per_token(layers: int, kv_heads: int, head_dim: int, bytes_per_value: int) -> int:
    return layers * 2 * kv_heads * head_dim * bytes_per_value


def a1_peak_estimate(n_params: int, layers: int, heads: int, kv_heads: int, head_dim: int,
                     intermediate: int, vocab: int, bytes_per_value: int, max_seq: int,
                     max_receiver_tokens: int, n_caches: int = 5, logit_copies: int = 6,
                     overhead_gb: float = 1.0) -> Dict[str, float]:
    """Peak memory (GB) of one A1 question at its longest point.

    n_caches: relayed caches the recorder keeps + the two teacher-forcing caches.
    logit_copies: [receiver tokens, vocab] logit tensors alive at once (two arms plus
    log-softmax / difference temporaries in logit_agreement).
    The attention term assumes one layer's full score matrix is materialized (eager or
    the math fallback of sdpa); fused kernels need less.
    """
    weights = n_params * bytes_per_value / GB
    caches = n_caches * max_seq * kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per_value) / GB
    logits = logit_copies * max_receiver_tokens * vocab * 4 / GB
    attention = heads * max_seq * max_seq * bytes_per_value / GB
    mlp = 3 * intermediate * max_seq * bytes_per_value / GB
    total = weights + caches + logits + attention + mlp + overhead_gb
    return {"weights": weights, "caches": caches, "logits": logits, "attention_one_layer": attention,
            "mlp_activations": mlp, "overhead": overhead_gb, "total": total}


def a1_worst_case_lengths(hop0_prompt: int, receiver_prompt: int, budget: int, n_agents: int) -> Dict[str, int]:
    """Longest sequence one A1 question can reach if every hop uses its full token budget.

    The final receiver sees every earlier prompt and output plus its own prompt and output.
    """
    total = hop0_prompt + budget + (n_agents - 1) * (receiver_prompt + budget)
    return {"max_seq": total, "max_receiver_tokens": receiver_prompt + budget}
