"""Translate one search/matrix condition (a params dict) into a real harness config.

Pure Python: no torch, no model, no data. The dry run uses it to show what can run.

make_plan(params) returns a ConditionPlan, or raises
- NotImplementedError when the harness cannot do what the params ask for (it never runs something else instead);
- ValueError when the params are malformed.
The runner also checks the model's RoPE type, from its config, before it loads any weights.

Every plan uses protocol v2 (docs/PROTOCOL_V2.md).
"""

from dataclasses import dataclass
from typing import Dict, Optional

from harness.delegation_arms import DelegationArm, delegation_arm
from harness.fanin_arms import FaninArm, fanin_arm
from harness.thinking import supports_thinking

# Kit dataset name -> name in run.py's loaders.
DATASET_NAMES = {"hotpotqa": "hotpotqa", "2wiki": "2wikimultihopqa", "longctx": "quality", "gsm8k": "gsm8k",
                 "musique": "musique", "mmlupro": "mmlupro"}

# Kit template name -> --d4_wording value. The prompts are in lakv/pipeline.py (PROMPT_SETS).
# v2_neutral_a ("neutral") was dropped: it is misleading in the wrong arms (docs/PROTOCOL_V2.md, section 6, point 11).
TEMPLATE_WORDINGS = {"v2_neutral_b": "b1", "v2_neutral_c": "b1_explicit"}

# Kit arm name -> config-name ending of the chain's cache arms.
CACHE_ARM_SUFFIX = {
    "real": "",
    "none": "_audit_dropped",
    "wrong": "_audit_length_matched",
    "zeroed": "_audit_zeroed",
    "random": "_audit_random",
    # decision D2 (lakv/filler.py): a cache of neutral filler text as long as the real arm's cache. Run real first.
    "none_filler": "_audit_filler_a",
}

DELEGATION_LAYOUTS = ("delegation", "delegation_v2")   # delegation_v2: docs/rlm_v2_plan.md

# Novelty wave (RESULTS_LOG R-096 to R-099), chain layout only: sender_tokens / sender_task (Exp 3), sender_system
# (Exp 4), band / band_op (Exp 5), depth / compression (Exp 6). See lakv/novelty_arms.py.
# mask_sender_sys (R-118): the receivers cannot attend to the sender's system-prompt suffix tokens (cache relay, arm real only).
NOVELTY_KEYS = ("sender_tokens", "sender_task", "sender_system", "mask_sender_sys", "band", "band_op", "depth", "compression")
KNOWN_KEYS = {"model", "dataset", "layout", "relay", "arm", "prompt_template", "max_new_tokens", "few_shot",
              "thinking", "content_matched", "frac_zeroed", "mask_damaged", "hidden_gold", "n_children",
              *NOVELTY_KEYS}
COMPRESSION_BASES = {"kivi4": "B_int4_kivi"}   # kit name -> the chain preset that quantizes every relayed hop
REQUIRED_KEYS = ("model", "dataset", "layout", "relay", "arm", "prompt_template", "max_new_tokens")
DEFAULT_N_CHILDREN = 2   # the fan-in of every finished cell; K > 2 is the ACL scaling experiment (matrix cells p2_fanin_k*)
STRUCTURED_DATASETS = ("hotpotqa", "2wiki")   # datasets with passage-level loaders (fan-in and delegation)
FANIN_DATASETS = STRUCTURED_DATASETS + ("mmlupro",)   # MMLU-Pro splits the ten answer options, not passages
# No passages: every agent sees the whole question, so the chain config is "A" (never "A_nopass").
WHOLE_QUESTION_DATASETS = ("gsm8k", "mmlupro")
MIN_CHILDREN, MAX_CHILDREN = 2, 5


@dataclass(frozen=True)
class ConditionPlan:
    model: str
    dataset: str           # the run.py loader name
    config_name: str       # the lakv.evaluator config name
    d4_wording: str
    max_new_tokens: int    # the token budget of every agent
    b1: bool               # content-matched control (logs/B1_DESIGN.md)
    layout: str = "chain"
    fanin: Optional[FaninArm] = None   # set for layout fanin (harness/fanin_arms.py)
    thinking: bool = False             # Qwen3 thinking mode (harness/thinking.py)
    delegation: Optional[DelegationArm] = None   # set for layout delegation (harness/delegation_arms.py)
    n_children: int = 2                # fan-in only: how many children split the passages (round-robin)
    # Chain only: attribute overrides for the pipeline's config, set after it is built (FixedBudgetEvaluator).
    # Keys are PipelineConfig / TextAgentPipelineConfig field names. Empty = the old behaviour.
    pipe_overrides: tuple = ()         # a tuple of (name, value) pairs, so the plan stays hashable
    depth: int = 2                     # relay hops of the chain (agents = depth + 1); 2 is the standard chain

    @property
    def needs_filler_lengths(self) -> bool:
        return self.config_name.endswith(CACHE_ARM_SUFFIX["none_filler"])

    @property
    def needs_donor_pool(self) -> bool:
        if self.fanin is not None:
            return self.fanin.needs_donor_pool
        if self.delegation is not None:
            return self.delegation.needs_donor_pool
        return self.config_name.endswith("_audit_length_matched")


def make_plan(params: Dict[str, object]) -> ConditionPlan:
    """The harness config for one condition. Raises instead of guessing."""
    check_keys(params)
    if "n_children" in params and params["layout"] != "fanin":
        raise NotImplementedError(f"n_children is a fan-in setting; layout {params['layout']!r} has no children to count")
    check_layout(params)
    check_dataset(params["dataset"])
    check_generation_settings(params)
    check_novelty_keys(params)
    if params["layout"] == "fanin":
        return make_fanin_plan(params)
    if params["layout"] in DELEGATION_LAYOUTS:
        return make_delegation_plan(params)
    return ConditionPlan(
        model=params["model"],
        dataset=DATASET_NAMES[params["dataset"]],
        config_name=chain_config_name(params),
        d4_wording=TEMPLATE_WORDINGS[params["prompt_template"]],
        max_new_tokens=params["max_new_tokens"],
        b1=bool(params.get("content_matched", False)),
        thinking=bool(params.get("thinking", False)),
        pipe_overrides=chain_overrides(params),
        depth=int(params.get("depth", 2)),
    )


def check_novelty_keys(params: Dict[str, object]) -> None:
    """The novelty-wave keys are chain settings. Anything they cannot be combined with raises here."""
    used = [key for key in NOVELTY_KEYS if key in params]
    if not used:
        return
    from lakv.novelty_arms import (ALL_BAND_NAMES, BAND_OPS, MAX_DEPTH, MIN_DEPTH, SENDER_SYSTEM_SUFFIXES, SENDER_TASKS)
    if params["layout"] != "chain":
        raise NotImplementedError(f"{used} are chain settings; layout {params['layout']!r} does not have them")
    if has_damage(params) or params.get("hidden_gold") is not None:
        raise NotImplementedError(f"{used} cannot be combined with content_matched, frac_zeroed or hidden_gold")
    if params.get("content_matched", False):
        # Experiment 3's "full text" arm (R-096 follow-up): the receiver re-reads the sender's whole stream as text, passages
        # included, while the sender is capped or given another task. Only the sender settings, and only the real arm
        # (the wrong arm's donors are built from standard chains, so a capped sender has no matching donors).
        if set(used) - {"sender_tokens", "sender_task"} or params["arm"] != "real":
            raise NotImplementedError(f"{used} cannot be combined with content_matched, frac_zeroed or hidden_gold "
                                      "(content_matched allows only sender_tokens / sender_task, and only the real arm)")
    if params.get("thinking", False):
        raise NotImplementedError(f"{used} with thinking: not defined")
    tokens = params.get("sender_tokens")
    if tokens is not None and (isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0):
        raise ValueError(f"sender_tokens must be an integer >= 0, got {tokens!r}")
    if "sender_task" in params and params["sender_task"] not in SENDER_TASKS:
        raise NotImplementedError(f"sender_task {params['sender_task']!r}: known tasks are {sorted(SENDER_TASKS)}")
    if "sender_system" in params and params["sender_system"] not in SENDER_SYSTEM_SUFFIXES:
        raise NotImplementedError(f"sender_system {params['sender_system']!r}: known are {sorted(SENDER_SYSTEM_SUFFIXES)}")
    if "mask_sender_sys" in params:
        if params["mask_sender_sys"] is not True:
            raise ValueError(f"mask_sender_sys must be true when given, got {params['mask_sender_sys']!r}")
        if "sender_system" not in params:
            raise NotImplementedError("mask_sender_sys hides the sender's system suffix, so it needs sender_system")
        if params["relay"] != "cache" or params["arm"] != "real":
            raise NotImplementedError("mask_sender_sys is defined for arm real with relay cache (a text relay carries no "
                                      "system prompt to hide)")
    if ("band" in params) != ("band_op" in params):
        raise ValueError("band and band_op go together")
    if "band" in params:
        if params["band"] not in ALL_BAND_NAMES or params["band_op"] not in BAND_OPS:
            raise NotImplementedError(f"band {params['band']!r} / band_op {params['band_op']!r}: bands {ALL_BAND_NAMES}, ops {BAND_OPS}")
        if params["relay"] != "cache" or params["arm"] != "real":
            raise NotImplementedError("band patching is defined for arm real with relay cache (the arm names the cache that "
                                      "is patched; band_op says how)")
    depth = params.get("depth", 2)
    if isinstance(depth, bool) or not isinstance(depth, int) or not MIN_DEPTH <= depth <= MAX_DEPTH:
        raise ValueError(f"depth must be an integer {MIN_DEPTH}..{MAX_DEPTH}, got {depth!r}")
    if "compression" in params:
        if params["compression"] not in COMPRESSION_BASES:
            raise NotImplementedError(f"compression {params['compression']!r}: known are {sorted(COMPRESSION_BASES)}")
        if params["relay"] != "cache" or params["arm"] != "real":
            raise NotImplementedError("compression is defined for arm real with relay cache (text has nothing to quantize)")
    if params["dataset"] not in ("hotpotqa", "2wiki", "musique", "gsm8k", "mmlupro"):
        raise NotImplementedError(f"{used} with dataset {params['dataset']!r}")
    if ("sender_task" in params or "sender_system" in params) and params["dataset"] in ("gsm8k", "mmlupro"):
        raise NotImplementedError("sender_task / sender_system are defined for the passage datasets (HotpotQA, 2Wiki, MuSiQue)")


def chain_overrides(params: Dict[str, object]) -> tuple:
    """The (name, value) pairs set on the built pipeline's config. Names are shared by both pipeline configs, except
    the band ones, which only the cache pipeline has (a band patches a relayed cache)."""
    from lakv.novelty_arms import SENDER_SYSTEM_SUFFIXES, band_layers  # noqa: F401  (band_layers is applied at build time)
    pairs = []
    if "sender_tokens" in params:
        pairs.append(("agent0_max_new_tokens", int(params["sender_tokens"])))
    if "sender_task" in params:
        pairs.append(("agent0_task", params["sender_task"]))
    if "sender_system" in params:
        pairs.append(("agent0_system_suffix", SENDER_SYSTEM_SUFFIXES[params["sender_system"]]))
    if params.get("mask_sender_sys"):
        pairs.append(("mask_region", "sender_suffix"))
    if "band" in params:
        pairs.append(("band_op", params["band_op"]))
        pairs.append(("band_name", params["band"]))   # resolved to layer indices once the model's depth is known
    return tuple(pairs)


def make_fanin_plan(params: Dict[str, object]) -> ConditionPlan:
    """The plan of a fan-in condition (B5). The config name is the relay and the arm."""
    check_fanin_params(params)
    arm = fanin_arm(params["arm"], params["relay"])
    name = f"fanin_{params['relay']}_{params['arm']}"
    return ConditionPlan(
        model=params["model"], dataset=DATASET_NAMES[params["dataset"]], config_name=name,
        d4_wording=TEMPLATE_WORDINGS[params["prompt_template"]], max_new_tokens=params["max_new_tokens"],
        b1=False, layout="fanin", fanin=arm, thinking=bool(params.get("thinking", False)),
        n_children=int(params.get("n_children", DEFAULT_N_CHILDREN)))


def make_delegation_plan(params: Dict[str, object]) -> ConditionPlan:
    """The plan of a delegation condition (the RLM root with sub-calls). The config name is the relay and the arm."""
    check_delegation_params(params)
    layout = params["layout"]
    arm = delegation_arm(params["arm"], params["relay"], layout)
    return ConditionPlan(
        model=params["model"], dataset=DATASET_NAMES[params["dataset"]],
        config_name=f"{layout}_{params['relay']}_{params['arm']}",
        d4_wording=TEMPLATE_WORDINGS[params["prompt_template"]], max_new_tokens=params["max_new_tokens"],
        b1=False, layout=layout, delegation=arm)


def check_delegation_params(params: Dict[str, object]) -> None:
    """Settings that the delegation does not have. The loader reads HotpotQA only, and the root reads the passages itself."""
    if params["dataset"] == "2wiki" and params["layout"] == "delegation":
        raise NotImplementedError("layout delegation with dataset '2wiki': the v1 loader reads HotpotQA only (use delegation_v2)")
    if params["dataset"] not in STRUCTURED_DATASETS:
        raise NotImplementedError(f"layout delegation with dataset {params['dataset']!r}: the loader reads HotpotQA and 2Wiki only")
    if params.get("thinking", False):
        raise NotImplementedError("layout delegation with thinking: the root and sub-call prompts close the <think> block")
    if params.get("content_matched", False):
        raise NotImplementedError("layout delegation with content_matched: not defined for the delegation")
    if params.get("hidden_gold") is not None:
        raise NotImplementedError("layout delegation with hidden_gold: the root reads all the passages itself")
    if has_damage(params):
        raise NotImplementedError("layout delegation with frac_zeroed: not defined for the delegation")


def check_fanin_params(params: Dict[str, object]) -> None:
    """Settings that the fan-in does not have. The loader reads HotpotQA only, and the aggregator sees no passages."""
    n_children = params.get("n_children", DEFAULT_N_CHILDREN)
    if not isinstance(n_children, int) or isinstance(n_children, bool) or not MIN_CHILDREN <= n_children <= MAX_CHILDREN:
        raise NotImplementedError(f"layout fanin with n_children={n_children!r}: need an integer in "
                                  f"{MIN_CHILDREN}..{MAX_CHILDREN} (HotpotQA has 10 passages)")
    if params["dataset"] not in FANIN_DATASETS:
        raise NotImplementedError(f"layout fanin with dataset {params['dataset']!r}: the fan-in loader reads HotpotQA, "
                                  "MMLU-Pro and 2Wiki only")
    if params["dataset"] == "mmlupro" and n_children != 2:
        raise NotImplementedError("layout fanin on mmlupro: the options split (A-E, F-J) is defined for 2 children")
    if params.get("content_matched", False):
        raise NotImplementedError("layout fanin with content_matched: not defined for the fan-in")
    if params.get("hidden_gold") is not None:
        raise NotImplementedError("layout fanin with hidden_gold: the aggregator sees no passages, the children see "
                                  "half each")
    if has_damage(params):
        raise NotImplementedError("layout fanin with frac_zeroed: not defined for the fan-in")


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
        return
    if layout in DELEGATION_LAYOUTS:
        return
    raise NotImplementedError(f"layout {layout!r} does not exist in the harness")


def check_dataset(dataset: str) -> None:
    if dataset in DATASET_NAMES:
        return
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
    thinking = params.get("thinking", False)
    if not isinstance(thinking, bool):
        raise ValueError(f"thinking must be true or false, got {thinking!r}")
    if thinking and not supports_thinking(params["model"]):
        raise NotImplementedError(f"thinking=true: {params['model']} has no thinking mode (only Qwen3 models do)")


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
    name = receiver_view_name(params) + CACHE_ARM_SUFFIX[arm]
    if params.get("band_op") == "wrong":
        name += CACHE_ARM_SUFFIX["wrong"]   # the donor the band is taken from
    if "compression" in params:
        # "A_nopass" -> "B_int4_kivi_nopass": same receivers, the preset that quantizes each relayed hop
        name = COMPRESSION_BASES[params["compression"]] + name[len("A"):]
    return name


def receiver_view_name(params: Dict[str, object]) -> str:
    """The chain config for what the receivers see. all_passages (no passages visible) is the default."""
    if params["dataset"] in WHOLE_QUESTION_DATASETS:
        return whole_question_view_name(params)
    hidden = params.get("hidden_gold", "all_passages")
    if hidden == "all_passages":
        return "A_nopass"
    if params["arm"] == "none_filler":
        raise NotImplementedError("arm none_filler is defined only when the receivers see no passages")
    if hidden == 0:
        return "A"
    if hidden not in (1, 2):
        raise NotImplementedError(f"hidden_gold={hidden!r}: only 0, 1, 2 and all_passages exist")
    if params["arm"] not in ("real", "none", "wrong"):
        raise NotImplementedError(f"hidden_gold={hidden} with arm {params['arm']!r}: the harness has only the real, "
                                  "none and wrong arms for it (lakv/evaluator.py, validate_hide_config)")
    return f"A_hidegold{hidden}"


def whole_question_view_name(params: Dict[str, object]) -> str:
    """GSM8K and MMLU-Pro have no passages to hide: the receivers see the whole question, which is the chain config A."""
    if params.get("hidden_gold") is not None:
        raise NotImplementedError(f"dataset {params['dataset']} with hidden_gold: there are no passages to hide")
    return "A"


def text_config_name(params: Dict[str, object]) -> str:
    if params.get("hidden_gold") is not None:
        raise NotImplementedError("hidden_gold with relay=text: the text pipeline cannot show a partial set of "
                                  "passages")
    if params["dataset"] in WHOLE_QUESTION_DATASETS and params["arm"] == "real":
        return "text_agent"   # the receivers see the whole question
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
    base = "A" if params["dataset"] in WHOLE_QUESTION_DATASETS else "A_nopass"
    if params["relay"] == "text":
        base += "_text"
    return base + CACHE_ARM_SUFFIX[params["arm"]]


def damaged_cache_config_name(params: Dict[str, object]) -> str:
    """C1: zero the LAST part of the real cache at every hop (the harness operator called 'fill').

    mask_damaged also hides the zeroed slots from attention."""
    if params["arm"] != "real" or params["relay"] != "cache" or params.get("hidden_gold") is not None:
        raise NotImplementedError("frac_zeroed works only with arm real, relay cache and the default hidden passages")
    percent = whole_percent(params["frac_zeroed"])
    mask_suffix = "_maskzero" if params.get("mask_damaged", False) else ""
    base = "A" if params["dataset"] in WHOLE_QUESTION_DATASETS else "A_nopass"
    return f"{base}_audit_real_fill{percent}{mask_suffix}"


def whole_percent(fraction: float) -> int:
    """0.05 -> 5. The harness takes whole percents from 1 to 99."""
    percent = round(fraction * 100)
    if abs(fraction * 100 - percent) > 1e-9 or not 1 <= percent <= 99:
        raise NotImplementedError(f"frac_zeroed={fraction}: only whole percents from 1 to 99 are supported")
    return percent
