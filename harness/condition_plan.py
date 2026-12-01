"""Translate one search/matrix condition (a params dict) into a real harness config.

Pure Python: no torch, no model, no data. The dry run uses it to show what can run.

make_plan(params) returns a ConditionPlan, or raises
- NotImplementedError when the harness cannot do what the params ask for (it never runs something else instead);
- ValueError when the params are malformed.

Every plan uses protocol v2 (docs/PROTOCOL_V2.md).
"""

from dataclasses import dataclass
from typing import Dict

# Kit dataset name -> name in run.py's loaders.
DATASET_NAMES = {"hotpotqa": "hotpotqa", "2wiki": "2wikimultihopqa"}

# Kit template name -> --d4_wording value. The prompts are in lakv/pipeline.py (PROMPT_SETS).
TEMPLATE_WORDINGS = {"v2_neutral_a": "neutral", "v2_neutral_b": "b1", "v2_neutral_c": "b1_explicit"}

# Kit arm name -> config-name ending of the chain's cache arms.
CACHE_ARM_SUFFIX = {
    "real": "",
    "none": "_audit_dropped",
    "wrong": "_audit_length_matched",
    "zeroed": "_audit_zeroed",
    "random": "_audit_random",
}

# The fan-in (B5) arms, and the v1 code each one would use once fan-in has protocol v2.
FANIN_V1_CODE = {
    "one_child_wrong": "causal_audit_mode='length_matched' with one causal_audit_child_idx",
    "one_child_none": "causal_audit_mode='dropped' with one causal_audit_child_idx",
    "length_matched": "causal_audit_mode='length_matched' with causal_audit_child_idx='all'",
    "shift_control": "causal_audit_mode='shift_control'",
    "reverse_merge": "reverse_child_merge_order=True",
    "aggregator_only": "causal_audit_mode='dropped' with causal_audit_child_idx='all'",
}

KNOWN_KEYS = {"model", "dataset", "layout", "relay", "arm", "prompt_template", "max_new_tokens", "few_shot",
              "thinking", "content_matched", "frac_zeroed", "mask_damaged", "hidden_gold"}
REQUIRED_KEYS = ("model", "dataset", "layout", "relay", "arm", "prompt_template", "max_new_tokens")

# Models with a known problem, so the dry run can show it without the network.
# The runner also checks the RoPE type of the model's own config before it loads any weights.
KNOWN_MODEL_PROBLEMS = {
    "meta-llama/Llama-3.1-8B-Instruct": (
        "model: 'llama3' RoPE uses the manual decode loop (lakv/pipeline.py), which D3 does not support: "
        "the sender's last token is relayed twice"),
}


@dataclass(frozen=True)
class ConditionPlan:
    model: str
    dataset: str           # the run.py loader name
    config_name: str       # the lakv.evaluator config name
    d4_wording: str
    max_new_tokens: int    # the token budget of every agent
    b1: bool               # content-matched control (logs/B1_DESIGN.md)

    @property
    def needs_donor_pool(self) -> bool:
        return self.config_name.endswith("_audit_length_matched")


def make_plan(params: Dict[str, object]) -> ConditionPlan:
    """The harness config for one condition. Raises instead of guessing."""
    check_keys(params)
    check_layout(params)
    check_model(params["model"])
    check_dataset(params["dataset"])
    check_generation_settings(params)
    return ConditionPlan(
        model=params["model"],
        dataset=DATASET_NAMES[params["dataset"]],
        config_name=chain_config_name(params),
        d4_wording=TEMPLATE_WORDINGS[params["prompt_template"]],
        max_new_tokens=params["max_new_tokens"],
        b1=bool(params.get("content_matched", False)),
    )


def check_keys(params: Dict[str, object]) -> None:
    unknown = sorted(set(params) - KNOWN_KEYS)
    if unknown:
        raise NotImplementedError(f"params: the harness has no setting for {unknown}")
    missing = [key for key in REQUIRED_KEYS if key not in params]
    if missing:
        raise ValueError(f"missing params: {missing}")
    if params["relay"] not in ("cache", "text"):
        raise ValueError(f"relay must be 'cache' or 'text', got {params['relay']!r}")


def check_layout(params: Dict[str, object]) -> None:
    layout = params["layout"]
    if layout == "chain":
        return
    if layout == "fanin":
        message = ("layout fanin: lakv/recursive_pipeline.py has no protocol v2 switches, and its aggregator prompt "
                   "('You have findings from multiple sub-agents') is false in the none arm")
        if params["arm"] in FANIN_V1_CODE:
            message += f"; arm {params['arm']} exists in v1 only ({FANIN_V1_CODE[params['arm']]})"
        raise NotImplementedError(message)
    if layout == "delegation":
        raise NotImplementedError(
            "layout delegation: lakv/rlm_repl_kv.py has D5 and D10, but its fixed prompts cannot take "
            "prompt_template, its root and sub-call budgets are not tied to max_new_tokens, and it does not "
            "record each agent's exact prompt")
    raise NotImplementedError(f"layout {layout!r} does not exist in the harness")


def check_model(model: str) -> None:
    if model in KNOWN_MODEL_PROBLEMS:
        raise NotImplementedError(KNOWN_MODEL_PROBLEMS[model])


def check_dataset(dataset: str) -> None:
    if dataset in DATASET_NAMES:
        return
    if dataset == "gsm8k":
        raise NotImplementedError(
            "dataset gsm8k: it has no neutral (D4) prompts, and there are no passages to hide, so the receiver "
            "always sees the whole question")
    if dataset == "longctx":
        raise NotImplementedError("dataset longctx: not chosen yet, so it has no loader, prompts or scorer")
    raise NotImplementedError(f"dataset {dataset!r} has no loader")


def check_generation_settings(params: Dict[str, object]) -> None:
    if params["prompt_template"] not in TEMPLATE_WORDINGS:
        raise NotImplementedError(f"prompt_template {params['prompt_template']!r} is not one of "
                                  f"{sorted(TEMPLATE_WORDINGS)}")
    budget = params["max_new_tokens"]
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError(f"max_new_tokens must be a positive integer, got {budget!r}")
    if params.get("few_shot", 0) != 0:
        raise NotImplementedError(f"few_shot={params['few_shot']}: there are no HotpotQA or 2Wiki examples, only a "
                                  "GSM8K set that is all or nothing")
    if params.get("thinking", False):
        raise NotImplementedError("thinking=true: enable_thinking=False is fixed in the prompts of both chain "
                                  "pipelines, and nothing decides whether <think> text is relayed or scored")


def chain_config_name(params: Dict[str, object]) -> str:
    """The evaluator config name of one chain condition."""
    if params.get("content_matched", False):
        return content_matched_config_name(params)
    if has_damage(params):
        return damaged_cache_config_name(params)
    if params["relay"] == "text":
        return text_config_name(params)
    return cache_config_name(params)


def has_damage(params: Dict[str, object]) -> bool:
    """True when some cache slots are zeroed. With none zeroed, mask_damaged has nothing to mask."""
    return params.get("frac_zeroed", 0) != 0


def cache_config_name(params: Dict[str, object]) -> str:
    arm = params["arm"]
    if arm not in CACHE_ARM_SUFFIX:
        raise NotImplementedError(f"arm {arm!r} does not exist for the chain")
    return receiver_view_name(params) + CACHE_ARM_SUFFIX[arm]


def receiver_view_name(params: Dict[str, object]) -> str:
    """The chain config for what the receivers see. The default (no hidden_gold key) hides every passage."""
    hidden = params.get("hidden_gold")
    if hidden is None:
        return "A_nopass"
    if hidden == "all":
        raise NotImplementedError(
            "hidden_gold=all is ambiguous: HotpotQA has exactly 2 gold passages, so 'all gold' repeats "
            "hidden_gold=2. If it means all 10 passages, that is the default setting. Please decide")
    if hidden == 0:
        return "A"
    if hidden not in (1, 2):
        raise NotImplementedError(f"hidden_gold={hidden!r}: only 0, 1 and 2 exist")
    if params["arm"] not in ("real", "none"):
        raise NotImplementedError(f"hidden_gold={hidden} with arm {params['arm']!r}: the harness has only the real "
                                  "and none arms for it (lakv/evaluator.py, validate_hide_config)")
    return f"A_hidegold{hidden}"


def text_config_name(params: Dict[str, object]) -> str:
    if params.get("hidden_gold") is not None:
        raise NotImplementedError("hidden_gold with relay=text: the text pipeline cannot show a partial set of "
                                  "passages")
    if params["arm"] != "real":
        raise NotImplementedError(f"arm {params['arm']!r} with relay=text needs content_matched=true, and even then "
                                  "only real and wrong exist")
    return "text_agent_nopass"


def content_matched_config_name(params: Dict[str, object]) -> str:
    """B1: the same material through either channel, with one shared donor for both wrong arms."""
    if params.get("hidden_gold") is not None or has_damage(params):
        raise NotImplementedError("content_matched cannot be combined with hidden_gold or frac_zeroed")
    if params["arm"] not in ("real", "wrong"):
        raise NotImplementedError(f"content_matched with arm {params['arm']!r}: only real and wrong exist")
    base = "A_nopass_text" if params["relay"] == "text" else "A_nopass"
    return base + CACHE_ARM_SUFFIX[params["arm"]]


def damaged_cache_config_name(params: Dict[str, object]) -> str:
    """C1: zero the LAST part of the real cache at every hop (the harness operator called 'fill')."""
    if params["arm"] != "real" or params["relay"] != "cache" or params.get("hidden_gold") is not None:
        raise NotImplementedError("frac_zeroed works only with arm real, relay cache and the default hidden passages")
    percent = whole_percent(params["frac_zeroed"])
    if params.get("mask_damaged", False):
        raise NotImplementedError("mask_damaged=true: D3 refuses _maskzero (lakv/pipeline.py, "
                                  "_check_switch_support), so masking cannot run under protocol v2")
    return f"A_nopass_audit_real_fill{percent}"


def whole_percent(fraction: float) -> int:
    """0.05 -> 5. The harness takes whole percents from 1 to 99."""
    percent = round(fraction * 100)
    if abs(fraction * 100 - percent) > 1e-9 or not 1 <= percent <= 99:
        raise NotImplementedError(f"frac_zeroed={fraction}: only whole percents from 1 to 99 are supported")
    return percent
