"""run.py --repetition_penalty: set the repetition penalty of the chain presets for one run.

Until now run.py had no penalty flag, so a v2 pilot could only run at the preset's 1.05 (logs/V2_PILOT_PLAN.md). The flag changes the
generation setting of the "A" preset, which every chain arm (A_nopass, its audit arms, the text-stream arms) is built from, the same
way scripts/rep_penalty_rerun.py does. Without the flag nothing changes. Configs built from other presets (single_agent, text_agent,
B_*, C, D, E) do not read the "A" preset, so the flag is refused for them instead of silently doing nothing.
"""

from typing import Dict, Optional, Sequence

CHAIN_PRESET = "A"


def chain_base_name(cfg_name: str) -> str:
    """The preset a config name is built from ("A_nopass_text_audit_length_matched" -> "A")."""
    from lakv.b1 import split_text_stream
    from lakv.evaluator import parse_audit_config_name

    plain_name, _is_text_stream = split_text_stream(cfg_name)
    return parse_audit_config_name(plain_name)[0]


def check_penalty_configs(configs: Sequence[str], value: Optional[float]) -> None:
    """Refuse a penalty override when some config would not read it."""
    if value is None:
        return
    for cfg_name in configs:
        if chain_base_name(cfg_name) != CHAIN_PRESET:
            raise ValueError(f"--repetition_penalty is set, but {cfg_name!r} is not built from the {CHAIN_PRESET!r} preset, "
                             f"so it would keep its own penalty. Run it in a separate command without the flag.")


def apply_repetition_penalty(presets: Dict[str, object], value: Optional[float]) -> bool:
    """Set the penalty on the chain preset. Returns True if it changed anything (False for value None)."""
    if value is None:
        return False
    if value <= 0:
        raise ValueError(f"--repetition_penalty must be positive, got {value}")
    preset = presets[CHAIN_PRESET]
    generation_kwargs = dict(preset.generation_kwargs)
    generation_kwargs["repetition_penalty"] = value
    preset.generation_kwargs = generation_kwargs
    return True
