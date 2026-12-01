"""Qwen3 thinking mode: what is scored (docs/PROTOCOL_V2.md, section 7).

The rule, decided once:
- The relayed cache (and the relayed text) holds the <think> block exactly as the sender generated it. It is what the sender
  computed, so nothing is cut out of what the receiver gets.
- Scoring reads only the text after the last </think> of the FINAL agent's output.
- If the final agent's output has no </think>, the answer was never reached. The question is scored as wrong and its
  final agent is counted as having hit its limit, so the matrix summary's "limit hits excluded" accuracy leaves it out.

Pure Python: no torch, no model.
"""

from typing import Optional

THINK_CLOSE = "</think>"
QWEN3_MARKER = "Qwen3"


def answer_after_thinking(output: str) -> Optional[str]:
    """The text after the last </think>, or None when the output has no </think>."""
    position = output.rfind(THINK_CLOSE)
    if position == -1:
        return None
    return output[position + len(THINK_CLOSE):].strip()


def text_to_score(output: str, thinking: bool) -> Optional[str]:
    """What the scorer reads. Without thinking mode it is the whole output. None means: no </think>, the answer was
    not reached."""
    if not thinking:
        return output
    return answer_after_thinking(output)


def supports_thinking(model_name: str) -> bool:
    """Only the Qwen3 models have a thinking mode (the other chat templates ignore the flag)."""
    return QWEN3_MARKER in model_name
