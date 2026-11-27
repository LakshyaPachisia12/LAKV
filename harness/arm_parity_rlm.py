"""RLM, text-relay and precision helpers for the arm-parity audit (tested in tests/test_arm_parity_harness.py).

Everything works on saved transcripts, source text, tokenizers and generation configs. No model weights.
"""

import ast
import inspect
import re
import textwrap
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from lakv.rlm_repl_kv import NEUTRAL_DECISION_CUE

# The sentence lakv/rlm_repl_kv.py appends after every kv-channel splice (see tests for the source check).
RLM_KV_DECISION_CUE = (
    "A sub-call's answer was just added to your context above. If you now have enough information "
    "to answer the question, call final_answer(...) instead of checking more passages."
)
CUE_TEXTS = {"legacy": RLM_KV_DECISION_CUE, "none": "", "neutral": NEUTRAL_DECISION_CUE}
CODE_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)
LLM_QUERY_ASSIGNMENT = re.compile(r"(\w+)\s*=\s*llm_query\s*\(")


# ── source checks ───────────────────────────────────────────────────────────


def string_literals_in(function: Callable) -> List[str]:
    """Every string literal in a function's source (adjacent literals are already concatenated by the parser)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    return [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)]


def source_contains_literal(function: Callable, text: str) -> bool:
    return text in string_literals_in(function)


# ── RLM context after a delegated call ──────────────────────────────────────


def turn_marker_text(tokenizer) -> str:
    """The chat-template tail lakv/rlm_repl_kv.py appends after a kv splice (same derivation as _turn_marker_ids)."""
    placeholder = "PLACEHOLDER"
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": placeholder}], tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    return rendered[rendered.index(placeholder) + len(placeholder):]


def token_ids_of(tokenizer, text: str) -> List[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def marker_and_cue_tokens(tokenizer, cue: str = "legacy") -> Dict[str, object]:
    """Token counts of the turn marker and of the cue variant `cue` (legacy, none or neutral; D5)."""
    marker = turn_marker_text(tokenizer)
    return {"marker_text": marker, "marker_tokens": len(token_ids_of(tokenizer, marker)),
            "cue_tokens": len(token_ids_of(tokenizer, CUE_TEXTS[cue]))}


def delegating_sessions(records: Sequence[dict], n: int) -> List[dict]:
    """The first n sessions that made at least one llm_query call."""
    chosen = []
    for record in records:
        if record.get("llm_query_calls", 0) > 0 and record.get("child_texts"):
            chosen.append(record)
        if len(chosen) == n:
            break
    return chosen


def call_composition(arm: str, tokenizer, child_text: str, audit_log: Optional[dict],
                     marker_cue: Dict[str, object]) -> Dict[str, object]:
    """What the root's context gains after one delegated call, per arm. Positions are cache positions.

    text:   no cache splice; the child's text is appended as '[stdout]' text (all printed results of the turn).
    real:   the child's answer region is spliced as KV, then the turn marker and the decision cue.
    none:   nothing spliced; the turn marker and the decision cue are still appended.
    zeroed / random: a synthetic block of the real answer region's length, then marker and cue.
    padded: a donor's answer region cut or zero-padded to the real length, then marker and cue.
    wrong:  a donor's answer region within 5% of the real length, unmodified, then marker and cue.
    """
    answer_tokens = len(token_ids_of(tokenizer, child_text))
    stdout_text = f"[stdout]\n[llm_query result] {child_text}\n"
    entry: Dict[str, object] = {"arm": arm, "child_answer_tokens": answer_tokens, "spliced_positions": 0,
                                "spliced_content": "none", "text_tokens_appended": 0,
                                "turn_marker_tokens": 0, "cue_tokens": 0}
    if arm == "text":
        entry["text_tokens_appended"] = len(token_ids_of(tokenizer, stdout_text))
        entry["spliced_content"] = "the child's text, as plain text"
        return entry
    entry["turn_marker_tokens"] = marker_cue["marker_tokens"]
    entry["cue_tokens"] = marker_cue["cue_tokens"]
    if arm == "none":
        return entry
    if arm == "real":
        entry["spliced_positions"] = answer_tokens
        entry["spliced_content"] = "the child's real answer"
    elif arm in ("zeroed", "random"):
        entry["spliced_positions"] = answer_tokens
        entry["spliced_content"] = "zeros" if arm == "zeroed" else "random noise"
    elif arm == "padded":
        entry["spliced_positions"] = answer_tokens
        entry["spliced_content"] = "a donor's answer, cut or zero-padded to this length"
    elif arm == "wrong":
        donor_len = (audit_log or {}).get("donor_cache_len", answer_tokens)
        entry["spliced_positions"] = int(donor_len)
        entry["spliced_content"] = "a donor's answer, unmodified, within 5% of this length"
    return entry


# ── the sandbox's text path ─────────────────────────────────────────────────


def code_blocks(record: dict) -> List[str]:
    """The first fenced code block of every root turn in a saved session."""
    blocks = []
    for turn in record.get("turn_texts", []):
        match = CODE_BLOCK.search(turn)
        if match:
            blocks.append(match.group(1))
    return blocks


def sandbox_text_path_use(records: Sequence[dict]) -> Dict[str, int]:
    """How often the root's code kept llm_query's returned string in a variable, and reused it later.

    llm_query returns the child's decoded text to the root's Python code in every channel. In kv channels
    its printed echo is not shown to the root on a turn that splices a cache, but a variable would survive.
    """
    n_sessions = 0
    n_assign = 0
    n_later_use = 0
    n_direct = 0
    for record in records:
        if record.get("skipped") or "turn_texts" not in record:
            continue
        n_sessions += 1
        names: set = set()
        later = False
        for code in code_blocks(record):
            if re.search(r"final_answer\s*\(\s*llm_query\s*\(", code):
                n_direct += 1
            if names and any(re.search(rf"\b{name}\b", code) for name in names):
                later = True
            names |= set(LLM_QUERY_ASSIGNMENT.findall(code))
        n_assign += 1 if names else 0
        n_later_use += 1 if later else 0
    return {"sessions": n_sessions, "assign_return_to_variable": n_assign,
            "variable_mentioned_in_later_turn": n_later_use, "final_answer_of_llm_query_call": n_direct}


# ── precision flags ─────────────────────────────────────────────────────────

PRECISION_ATTRIBUTES = [
    "torch.backends.cuda.matmul.allow_tf32",
    "torch.backends.cudnn.allow_tf32",
    "torch.backends.fp32_precision",
    "torch.backends.cuda.matmul.fp32_precision",
    "torch.backends.cudnn.fp32_precision",
    "torch.backends.cudnn.conv.fp32_precision",
]


def read_attribute(root, dotted: str):
    """Value of e.g. 'torch.backends.cudnn.allow_tf32' relative to `root` (the torch module), or a note."""
    obj = root
    for part in dotted.split(".")[1:]:
        try:
            obj = getattr(obj, part)
        except AttributeError:
            return "(attribute not present in this torch version)"
    return obj


def precision_flags(torch_module) -> Dict[str, object]:
    flags = {name: read_attribute(torch_module, name) for name in PRECISION_ATTRIBUTES}
    flags["torch.get_float32_matmul_precision()"] = torch_module.get_float32_matmul_precision()
    return flags


SETTER_PATTERN = re.compile(r"allow_tf32\s*=|set_float32_matmul_precision\s*\(|fp32_precision\s*=|"
                            r"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE|NVIDIA_TF32_OVERRIDE")


def find_precision_setters(roots: Iterable[Path], suffixes: Sequence[str] = (".py", ".sh", ".bat", ".ps1")) -> List[dict]:
    """Lines under `roots` that set a precision flag or the NVIDIA TF32 override (assignments and calls)."""
    hits = []
    for root in roots:
        root = Path(root)
        paths = [root] if root.is_file() else sorted(root.rglob("*"))
        for path in paths:
            if path.suffix not in suffixes or not path.is_file():
                continue
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for number, line in enumerate(lines, start=1):
                if SETTER_PATTERN.search(line):
                    hits.append({"file": str(path), "line": number, "text": line.strip()})
    return hits
