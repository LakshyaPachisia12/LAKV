"""Export every prompt of the matrix, for the paper's prompts appendix (reviewer request).

  python scripts/export_prompts.py                       # writes docs/prompts_appendix.md and docs/prompts_appendix.tex
  python scripts/export_prompts.py --no_tokenizers       # skip rendering the chat templates of cached tokenizers

For every layout x dataset x template of configs/matrix.yaml it writes the exact system prompt of each agent (the strings
come from the code, not from a copy), the user message each agent gets with a placeholder question, what the relay puts in
front of each receiver in every arm, the chat template of every model, and the generation settings. It then checks every
receiver sentence against every arm (harness/prompt_truth.py) and lists the sentences that are not true in some arm.

No model is loaded. Tokenizers are read from the local Hugging Face cache only (files, no weights, no network).
The LaTeX file needs \\usepackage{fancyvrb}.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import OrderedDict

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from harness.condition_plan import DATASET_NAMES, TEMPLATE_WORDINGS  # noqa: E402
from harness.prompt_truth import (ARM_FACTS, UNKNOWN, check_prompt,  # noqa: E402
                                  split_sentences)
from lakv.pipeline import PipelineConfig, neutral_prompt_set  # noqa: E402
from lakv.quality import question_blob  # noqa: E402
from lakv.recursive_pipeline import CHILD_SYSTEM_PROMPT as FANIN_CHILD_PROMPT  # noqa: E402
from lakv.recursive_pipeline import neutral_aggregator_prompt  # noqa: E402
from lakv.rlm_repl_kv import CHILD_SYSTEM_PROMPT as DELEGATION_CHILD_PROMPT  # noqa: E402
from lakv.rlm_repl_kv import rlm_system_prompt, root_system_prompt  # noqa: E402
from lakv_v2.pipeline.text_agent import question_only, receiver_user_content  # noqa: E402

PLACEHOLDER_QUESTION = "[QUESTION]"
PLACEHOLDER_PASSAGES = "[THE 10 PASSAGES]"
PLACEHOLDER_TEXT = "[THE PREVIOUS AGENT'S TEXT]"
ROLE_NAMES = ["Reasoner", "Verifier", "Finalizer"]
FLAG_MARK = "NOT TRUE IN SOME ARM"

# Matrix arm -> the arm of harness/prompt_truth.ARM_FACTS it is checked as. Where an arm is only partly like one of them
# the stricter reading is used (one child dropped or wrong is checked as none or wrong, so a sentence that is false there is
# not missed).
FACTS_KEY = {"real": "real", "none": "none", "none_filler": "filler_a", "wrong": "wrong", "zeroed": "zeroed", "random": "random",
             "real@text": "text_real", "wrong@text": "text_wrong",
             "one_child_wrong_c0": "wrong", "one_child_wrong_c1": "wrong",
             "one_child_none_c0": "none", "one_child_none_c1": "none",
             "shift_control": "wrong", "reverse_merge": "real", "fanin_text_ids": "real",
             # paper 2 merge arms: both children's real content reaches the aggregator in every one of them.
             "merge_concat": "real", "merge_right_aligned": "real", "merge_reencode": "real",
             "merge_reencode_evidence": "real", "merge_bias_b1": "real", "merge_bias_b2": "real",
             "merge_bias_b4": "real", "merge_left_aligned": "real", "merge_right_gap500": "real",
             "merge_right_gap1000": "real", "merge_concat_rev": "real", "merge_right_aligned_rev": "real",
             "merge_concat_kivi": "real", "merge_right_aligned_kivi": "real", "merge_right_aligned_kivi_rev": "real",
             "merge_right_aligned_int8": "real", "merge_right_aligned_kivi_konly": "real", "merge_right_aligned_kivi_vonly": "real",
             "merge_right_aligned_kivi_full": "real", "merge_right_aligned_k4v8": "real",
             # Experiment 1 (R-094): the same real content, one pass with a block-diagonal or shared-sink mask / sink-stripped merge
             "merge_right_aligned_nosink1": "real", "merge_right_aligned_nosink4": "real",
             "fanin_joint_concat": "real", "fanin_joint_ra": "real", "fanin_joint_sink4": "real", "fanin_joint_ra_nosink4": "real",
             "fanin_joint_ra_nosink1": "real", "fanin_joint_ctx": "real", "fanin_joint_ra_ctx": "real",
             # X4 delegation arms: the real sub-call's content reaches the root in both
             "real_prefix": "real", "real_context": "real", "real_sinks_only": "real", "real_top10_ctx": "real", "real_bare@text": "text_real"}

# Wave A pruned merges (R-064): real content reaches the aggregator, only part of each child's prompt tokens.
PRUNE_ARM_NAMES = ([f"merge_pruned{p}_{s}" for p in (10, 20, 30, 100) for s in ("concat", "right_aligned")]
                   + [f"merge_random{p}_right_aligned" for p in (10, 20, 30)])
FACTS_KEY.update({name: "real" for name in PRUNE_ARM_NAMES})

# What the relay puts in front of a receiver, by arm. Chain wording; the layouts adapt it in relay_text().
CACHE_RELAY = {
    "real": "the real KV cache of the earlier agents' whole stream (their system prompts, user messages and generated "
            "text, each turn ended by its stop token)",
    "none": "nothing: the cache is dropped and the receiver starts from its own prompt",
    "none_filler": "a cache of one neutral sentence repeated, as long as the real cache at that hop",
    "wrong": "the cache of a donor question for the same hop, within 5% of the real cache's length (donors are questions "
             "300 to 399)",
    "zeroed": "a cache of the same shape and length as the real one, all zeros",
    "random": "a cache of the same shape and length as the real one, seeded random noise at the real cache's scale",
}

# Sentences that the generic check cannot see, found by reading the code. Each entry: the phrase, the arms where it is
# not true, why, and where that was read. The v2 prompts no longer contain them (docs/PROTOCOL_V2.md section 8); the entries
# stay so that the check flags them if they ever come back.
KNOWN_FALSE = {
    "delegation": [
        {"phrase": "will be shown back to you",
         "arms": ["real", "none", "wrong", "zeroed", "random"],
         "reason": "in the kv channel a turn that calls llm_query gets only a turn marker back, not the output of its "
                   "print(); the output is shown on turns without a sub-call (and in the text channel)",
         "source": "lakv/rlm_repl_kv.py: the kv branch after a splice extends the cache with the turn marker only; the "
                   "'[stdout]' text is added in the other branch. Read, not run."},
        {"phrase": "reason about what comes back",
         "arms": ["none", "zeroed", "random"],
         "reason": "in these arms nothing useful comes back from a sub-call",
         "source": "comment above RLM_NEUTRAL_NOTES in lakv/rlm_repl_kv.py. Read, not run."},
        {"phrase": "reports back what happened",
         "arms": ["real", "none", "wrong", "zeroed", "random"],
         "reason": "the v1 worked example says the system always reports the code's result as a separate message; a kv-channel "
                   "turn that calls llm_query gets none",
         "source": "same branch of lakv/rlm_repl_kv.py as above. Read, not run."},
        {"phrase": "then reports back to you",
         "arms": ["real", "none", "wrong", "zeroed", "random"],
         "reason": "same as above, in the worked example",
         "source": "same as above. Read, not run."},
    ],
}

CHAT_TEMPLATE_NAMES = [
    ("Qwen/Qwen2.5", "ChatML (<|im_start|>role ... <|im_end|>); no BOS token"),
    ("Qwen/Qwen3", "ChatML with thinking control: with enable_thinking=False the generation prompt carries an empty "
                   "<think></think> block; thinking cells use enable_thinking=True"),
    ("meta-llama/Llama-3", "Llama 3 header format (<|start_header_id|>role<|end_header_id|> ... <|eot_id|>); BOS "
                           "<|begin_of_text|>"),
    ("mistralai/Mistral-7B-Instruct-v0.3", "Mistral [INST] ... [/INST] format; BOS <s>, turns closed by </s>"),
]


# ── the matrix, grouped ─────────────────────────────────────────────────────────────────────────────────────────

def group_cells(matrix):
    """{(layout, dataset, content_matched): [arms in order of first appearance]} over the cells of the matrix."""
    groups = OrderedDict()
    for cell in matrix["cells"]:
        key = (cell["layout"], cell["dataset"], bool(cell.get("overrides", {}).get("content_matched")))
        arms = groups.setdefault(key, [])
        for arm in cell["arms"]:
            if arm not in arms:
                arms.append(arm)
    return groups


def models_in(matrix):
    return [matrix["models"][key]["name"] for key in matrix["models"]]


# ── prompts ─────────────────────────────────────────────────────────────────────────────────────────────────────

def question_blob_for(dataset):
    """The question text the pipelines are given, with placeholders (the formats of run.py and lakv/quality.py)."""
    if dataset == "gsm8k":
        return PLACEHOLDER_QUESTION
    if dataset == "longctx":
        options = [f"[OPTION {letter}]" for letter in "ABCD"]
        return question_blob("[THE ARTICLE]", PLACEHOLDER_QUESTION, options)
    return f"Context:\n{PLACEHOLDER_PASSAGES}\n\nQuestion: {PLACEHOLDER_QUESTION}"


def system_prompts(layout, dataset, wording):
    """[(agent name, system prompt)] of one layout, dataset and wording. The same in every arm (protocol D4)."""
    if layout == "chain":
        prompts = neutral_prompt_set(DATASET_NAMES[dataset], wording)
        return list(zip(ROLE_NAMES, prompts))
    if layout == "fanin":
        return [("Child 0", FANIN_CHILD_PROMPT), ("Child 1", FANIN_CHILD_PROMPT),
                ("Aggregator", neutral_aggregator_prompt(wording))]
    if layout == "delegation":
        return [("Root", rlm_system_prompt(wording)), ("Sub-call", DELEGATION_CHILD_PROMPT)]
    if layout == "delegation_v2":
        return [("Root", root_system_prompt(wording, True)), ("Sub-call", DELEGATION_CHILD_PROMPT)]
    raise ValueError(f"unknown layout {layout!r}")


def chain_users(dataset, channel):
    """[(agent, user message)] of the chain. channel: 'cache' (also the B1 text stream) or 'text' (text relay)."""
    blob = question_blob_for(dataset)
    users = [("Reasoner", blob)]
    for hop in (1, 2):
        if channel == "text":
            content = receiver_user_content(blob, ROLE_NAMES[hop - 1], PLACEHOLDER_TEXT + " + stop token", "none", None,
                                            receiver_sees_passages=False)
        else:
            content = question_only(blob) if dataset != "gsm8k" else blob
        users.append((ROLE_NAMES[hop], content))
    return users


def fanin_users(channel):
    child = f"Passages:\n[THE PASSAGES OF THIS CHILD]\n\nQuestion: {PLACEHOLDER_QUESTION}"
    if channel == "text":
        findings = "\n\n".join(f"Sub-agent {i}: {PLACEHOLDER_TEXT} + stop token" for i in range(2))
        aggregator = f"{findings}\n\nQuestion: {PLACEHOLDER_QUESTION}"
    else:
        aggregator = f"Question: {PLACEHOLDER_QUESTION}"
    return [("Child 0", child), ("Child 1", child), ("Aggregator", aggregator)]


def delegation_users():
    return [("Root", f"Question: {PLACEHOLDER_QUESTION}   (the passages are not in the prompt: they are the variable "
                     "`passages` of the root's Python session)"),
            ("Sub-call", "[THE TEXT THE ROOT'S CODE PASSED TO llm_query, usually a passage and the question]")]


def users_for(layout, dataset, channel):
    if layout == "chain":
        return chain_users(dataset, channel)
    if layout == "fanin":
        return fanin_users(channel)
    return delegation_users()


def relay_text(layout, dataset, arm, content_matched):
    """What reaches the receiver in this arm, in words."""
    name, _, relay = arm.partition("@")
    if layout == "chain":
        if relay == "text" and content_matched:
            donor = "a donor question's" if name == "wrong" else "the question's own"
            return (f"{donor} earlier stream written as text (decoded, then tokenised again) in front of the receiver's "
                    "own prompt; same content as the cache arm")
        if relay == "text":
            return ("no cache; the previous agent's decoded text is written into the receiver's user message "
                    "(user message of the text channel above)")
        return CACHE_RELAY[name]
    if layout == "fanin":
        return fanin_relay_text(name, relay)
    return delegation_relay_text(name, relay)


FANIN_RELAY = {
    "real": "both children's real caches, merged and RoPE-shifted",
    "none": "both children's caches dropped: the aggregator starts from its own prompt",
    "wrong": "both children's caches replaced by donor children's caches, each within 5% of the real length",
    "zeroed": "both children's caches replaced by zeros of the same shape",
    "random": "both children's caches replaced by seeded noise of the same shape and scale",
    "one_child_wrong_c0": "child 0 replaced by a donor child's cache; child 1 real",
    "one_child_wrong_c1": "child 1 replaced by a donor child's cache; child 0 real",
    "one_child_none_c0": "child 0's cache dropped; child 1 real",
    "one_child_none_c1": "child 1's cache dropped; child 0 real",
    "shift_control": "both children's caches replaced by donor caches that keep the real positions",
    "reverse_merge": "both children's real caches, merged in reverse order",
    "fanin_text_ids": "no cache: both children's whole streams (prompt, output, stop token) as input ids, then the aggregator prompt",
    "merge_concat": "both children's real caches (replayed), merged as in the real arm",
    "merge_right_aligned": "both children's real caches (replayed), each rotated so its last token sits right before the aggregator",
    "merge_reencode": "both children's real caches (replayed), merged; the children's texts are also written into the aggregator's message",
    "merge_reencode_evidence": "both children's prompt caches only (system, passages, question); the children's texts are written into the aggregator's message",
    "merge_bias_b1": "both children's real caches (replayed), merged; attention to every child but the last raised by +1 logit",
    "merge_bias_b2": "both children's real caches (replayed), merged; attention to every child but the last raised by +2 logits",
    "merge_bias_b4": "both children's real caches (replayed), merged; attention to every child but the last raised by +4 logits",
    "merge_left_aligned": "both children's real caches (replayed), each rotated to start at the same position, the longest ending right before the aggregator",
    "merge_right_gap500": "both children's real caches (replayed), right-aligned, then both moved 500 positions further from the aggregator",
    "merge_right_gap1000": "both children's real caches (replayed), right-aligned, then both moved 1000 positions further from the aggregator",
    "merge_concat_rev": "both children's real caches (replayed), concatenated in the REVERSE order (child 1 first, then child 0)",
    "merge_right_aligned_rev": "both children's real caches (replayed), put in the reverse slot order, then right-aligned (same positions as merge_right_aligned)",
    "merge_concat_kivi": "both children's real caches (replayed), each quantized to 4 bits (KIVI-style) and restored, then concatenated",
    "merge_right_aligned_kivi": "both children's real caches (replayed), each quantized to 4 bits (KIVI-style) and restored, then right-aligned",
    "merge_right_aligned_kivi_rev": "as merge_right_aligned_kivi, with the children in the reverse slot order",
    "merge_right_aligned_int8": "both children's real caches (replayed), each quantized to 8 bits and restored, then right-aligned",
    "merge_right_aligned_kivi_konly": "as merge_right_aligned_kivi, but only the keys are quantized (values stay bf16)",
    "merge_right_aligned_kivi_vonly": "as merge_right_aligned_kivi, but only the values are quantized (keys stay bf16)",
    "merge_right_aligned_kivi_full": "as merge_right_aligned_kivi, but the values are quantized per token (KIVI's full recipe)",
    "merge_right_aligned_k4v8": "as merge_right_aligned_kivi for the keys (4-bit, per channel); the values are sent as int8",
    "merge_right_aligned_nosink1": "as merge_right_aligned, but the aggregator cannot attend to the first token of every child but the first",
    "merge_right_aligned_nosink4": "as merge_right_aligned, but the aggregator cannot attend to the first 4 tokens of every child but the first",
    "fanin_joint_concat": "no cache: both children's whole streams as input ids in ONE pass, each child attending only to itself (block-diagonal), contiguous positions; reproduces merge_concat",
    "fanin_joint_ra": "as fanin_joint_concat with right-aligned positions (each child's last token right before the aggregator); reproduces merge_right_aligned",
    "fanin_joint_sink4": "as fanin_joint_concat, but every later child may also attend to the first 4 tokens of the stream (one shared sink)",
    "fanin_joint_ra_nosink4": "as fanin_joint_ra, but the aggregator cannot attend to the first 4 tokens of every child but the first",
    "fanin_joint_ra_nosink1": "as fanin_joint_ra, but the aggregator cannot attend to the first token of every child but the first",
    "fanin_joint_ctx": "no cache: both children's whole streams as input ids in ONE pass with full causal attention and contiguous positions (a re-implementation of fanin_text_ids, its gate)",
    "fanin_joint_ra_ctx": "as fanin_joint_ctx, but each child's positions are right-aligned (each child's last token right before the aggregator)",
}


def prune_relay_text(name):
    """merge_pruned20_right_aligned / merge_random20_right_aligned -> what the aggregator is given."""
    kind, strategy = name[len("merge_"):].split("_", 1)
    chosen = "attends to most" if kind.startswith("pruned") else "keeps at random"
    percent = kind.replace("pruned", "").replace("random", "")
    placed = "concatenated" if strategy == "concat" else "each ending right before the aggregator"
    return (f"every child's real cache (replayed) cut to its first 8 tokens, {percent}% of its prompt tokens that the "
            f"pruning step {chosen}, and its whole answer; {placed}")


FANIN_RELAY.update({name: prune_relay_text(name) for name in PRUNE_ARM_NAMES})


def fanin_relay_text(name, relay):
    if relay == "text":
        return "no cache; both children's decoded texts are written into the aggregator's user message"
    return FANIN_RELAY[name]


def delegation_relay_text(name, relay):
    if relay == "text" and name == "real_bare":
        return "the sub-call's answer is appended to the root's context as bare tokens, then a turn marker (no label)"
    if relay == "text":
        return "the sub-call's answer is appended to the root's context as text ('[llm_query result] ...')"
    return ("after the sub-call the root's cache gets, " + {
        "real": "the sub-call's own cache (RoPE-shifted), then a turn marker",
        "real_prefix": "the sub-call's whole cache, its prompt and the gold passages included (RoPE-shifted), then a turn marker",
        "real_sinks_only": "the sub-call's first 8 cache tokens (attention sinks) plus its answer region (RoPE-shifted), then a turn marker",
        "real_top10_ctx": "the sub-call's first 8 tokens, the 10% of its prompt tokens its answer attends to most, and its answer region (RoPE-shifted), then a turn marker",
        "real_context": "the sub-call's prompt region (instructions, gold passages, query) WITHOUT its answer (RoPE-shifted), then a turn marker",
        "none": "only the turn marker (the sub-call's cache is not spliced)",
        "wrong": "a donor sub-call's answer region, then a turn marker",
        "zeroed": "zeros of the real splice's shape, then a turn marker",
        "random": "seeded noise of the real splice's shape, then a turn marker",
    }[name])


def channel_of(arm, content_matched):
    """Which user-message block an arm uses: 'text' only for the text relay of the plain (not content-matched) chain."""
    if "@" in arm and not content_matched:
        return "text"
    return "cache"


# ── truth checks ────────────────────────────────────────────────────────────────────────────────────────────────

def facts_arms(arms):
    """The distinct prompt_truth arms that the matrix arms of a group map to."""
    found = []
    for arm in arms:
        key = FACTS_KEY[arm]
        if key not in found:
            found.append(key)
    return found


def check_group(layout, dataset, wording, arms):
    """Flags for the receiver prompts of one group: sentences not true in some arm, misleading ones, unknown kinds, and the
    known-false phrases of the layout. The first agent's prompt is not checked against arms: its input is the same in every
    arm."""
    prompts = system_prompts(layout, dataset, wording)
    keys = facts_arms(arms)
    flags = {"false": [], "misleading": [], "unknown": [], "known_false": []}
    receivers = prompts[1:] if layout == "chain" else ([prompts[2]] if layout == "fanin" else [])
    for agent, prompt in receivers:
        result = check_prompt(prompt, keys)
        for row in result["false"]:
            flags["false"].append({"agent": agent, "sentence": row["sentence"], "arms": row["false_in"]})
        for row in result["misleading"]:
            flags["misleading"].append({"agent": agent, "sentence": row["sentence"], "arms": row["misleading_in"]})
        for sentence in result["unknown"]:
            flags["unknown"].append({"agent": agent, "sentence": sentence})
    for agent, prompt in prompts:
        for entry in KNOWN_FALSE.get(layout, []):
            if entry["phrase"] not in prompt:
                continue
            sentence = sentence_containing(prompt, entry["phrase"])
            arms_here = [arm for arm in arms if arm_in_known(arm, entry)]
            flags["known_false"].append(dict(entry, agent=agent, sentence=sentence, arms=arms_here))
    return flags


def arm_in_known(arm, entry):
    name = arm.partition("@")[0]
    if arm.endswith("@text"):
        return False
    return name in entry["arms"]


def sentence_containing(prompt, phrase):
    """The sentence of a prompt that holds the phrase. Prompts with code blocks split oddly, so fall back to the line."""
    for sentence in split_sentences(prompt):
        if phrase in sentence:
            return sentence.replace("\n", " ")
    for line in prompt.splitlines():
        if phrase in line:
            return line.strip()
    return phrase


def has_flags(flags):
    return bool(flags["false"] or flags["known_false"])


# ── chat templates and generation settings ──────────────────────────────────────────────────────────────────────

def chat_template_name(model_name):
    for prefix, name in CHAT_TEMPLATE_NAMES:
        if model_name.startswith(prefix):
            return name
    return "not listed: add it to CHAT_TEMPLATE_NAMES"


def load_cached_tokenizer(model_name):
    """The model's tokenizer from the local cache, or None. Tokenizer files only, no weights, no network."""
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception:
        return None


def template_hash(tokenizer):
    template = getattr(tokenizer, "chat_template", None)
    if not template:
        return "no chat_template in the tokenizer"
    return hashlib.sha1(str(template).encode("utf-8")).hexdigest()[:10]


def render_chat(tokenizer, system, user, thinking):
    """The exact text the model sees for one system and user message, from its own chat template."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=thinking)


def chat_template_rows(models, loader=load_cached_tokenizer):
    """One row per model: name, template hash, bos and eos tokens, and a rendered example (None if not cached)."""
    rows = []
    example_system = neutral_prompt_set("hotpotqa", "b1")[1]
    example_user = question_only(question_blob_for("hotpotqa"))
    for model in models:
        tokenizer = loader(model) if loader else None
        row = {"model": model, "template": chat_template_name(model), "hash": "not checked (tokenizer not in the local cache)",
               "bos": None, "eos": None, "example": None, "example_thinking": None}
        if tokenizer is not None:
            row["hash"] = template_hash(tokenizer)
            row["bos"] = tokenizer.bos_token
            row["eos"] = tokenizer.eos_token
            try:
                row["example"] = render_chat(tokenizer, example_system, example_user, False)
                if "Qwen3" in model:
                    row["example_thinking"] = render_chat(tokenizer, example_system, example_user, True)
            except ValueError as error:   # a cached tokenizer without a chat template (the cache is incomplete)
                row["hash"] = f"cannot render: {str(error).split('!')[0]}"
        rows.append(row)
    return rows


def generation_settings(matrix, frozen_dir):
    """Rows of (setting, value, where it comes from)."""
    kwargs = PipelineConfig(use_layer_selection=False, compression_mode="none", use_offset_correction=False,
                            reconstruction_strategy="zeros", dataset="hotpotqa").generation_kwargs
    rows = [("decoding", "greedy (do_sample=False); temperature and top_p are unused", "lakv/pipeline.py generation_kwargs"),
            ("num_beams", str(kwargs["num_beams"]), "lakv/pipeline.py generation_kwargs"),
            ("repetition_penalty", str(kwargs["repetition_penalty"]) + ", over the current turn's generated tokens only "
             "(D1)", "lakv/pipeline.py; docs/PROTOCOL_V2.md"),
            ("token budget", "max_new_tokens, the same for every agent (every root turn and sub-call in delegation)",
             "harness/condition_runner.py"),
            ("thinking cells", "max_new_tokens 2048, enable_thinking=True; the answer is read after </think>",
             "configs/matrix.yaml overrides; harness/thinking.py"),
            ("stop", "each model's generation_config eos ids and its tokenizer eos; a relayed turn keeps its stop token (D3)",
             "docs/PROTOCOL_V2.md"),
            ("delegation", "at most 10 root turns per question", "lakv/rlm_repl_kv.py max_turns"),
            ("seed", "0; it sets the donor draw, the random arm's noise and which gold passage is hidden", "docs/RUNBOOK.md")]
    rows.append(("tuned settings", frozen_text(matrix, frozen_dir), "configs/frozen/<model>.json"))
    return rows


def frozen_text(matrix, frozen_dir):
    """The frozen max_new_tokens and template of each model, or a note that tuning has not finished."""
    parts = []
    for model in models_in(matrix):
        path = os.path.join(frozen_dir, model.split("/")[-1] + ".json")
        if not os.path.exists(path):
            parts.append(f"{model}: not frozen yet")
            continue
        with open(path) as f:
            frozen = json.load(f)
        pieces = [f"{relay}: " + ", ".join(f"{k}={v}" for k, v in frozen[relay].items() if not k.startswith("_"))
                  for relay in ("cache", "text") if relay in frozen]
        parts.append(f"{model}: " + "; ".join(pieces))
    return " | ".join(parts)


# ── markdown ────────────────────────────────────────────────────────────────────────────────────────────────────

def fence(text):
    return "```text\n" + text + "\n```\n"


def group_title(layout, dataset, content_matched):
    suffix = " (content-matched B1 cells)" if content_matched else ""
    return f"{layout} / {dataset}{suffix}"


def flag_lines(flags, layout):
    lines = []
    for row in flags["false"]:
        lines.append(f"- {FLAG_MARK} [{row['agent']}] \"{row['sentence']}\" false in: {', '.join(row['arms'])}")
    for row in flags["known_false"]:
        lines.append(f"- {FLAG_MARK} [{row['agent']}] \"{row['sentence']}\" false in: {', '.join(row['arms']) or '(none of this group)'}. "
                     f"Why: {row['reason']}. Source: {row['source']}")
    for row in flags["misleading"]:
        lines.append(f"- true but misleading [{row['agent']}] \"{row['sentence']}\" in: {', '.join(row['arms'])}")
    for row in flags["unknown"]:
        lines.append(f"- UNCLASSIFIED [{row['agent']}] \"{row['sentence']}\": the truth check has no rule for it")
    return lines


def build_markdown(matrix, frozen_dir, loader=load_cached_tokenizer):
    groups = group_cells(matrix)
    out = ["# Prompts appendix", "",
           "Generated by `python scripts/export_prompts.py` from the code and `configs/matrix.yaml`. Do not edit by hand.",
           "`[QUESTION]`, `[THE 10 PASSAGES]` and similar are placeholders. System prompts are copied from the code that runs.",
           "", "## 1. Generation settings", "", "| setting | value | source |", "|---|---|---|"]
    for setting, value, source in generation_settings(matrix, frozen_dir):
        out.append(f"| {setting} | {value} | {source} |")
    out += ["", "## 2. Chat templates", "", "| model | template | template hash | BOS | EOS |", "|---|---|---|---|---|"]
    template_rows = chat_template_rows(models_in(matrix), loader)
    for row in template_rows:
        out.append(f"| {row['model']} | {row['template']} | {row['hash']} | {row['bos']} | {row['eos']} |")
    out.append("")
    for row in template_rows:
        if row["example"] is not None:
            out += [f"Rendered example, {row['model']} (chain, HotpotQA, Verifier, wording b1, thinking off):", "",
                    fence(row["example"])]
        if row["example_thinking"] is not None:
            out += [f"Same, thinking on:", "", fence(row["example_thinking"])]

    summary, body = flag_summary_and_body(groups)
    out += ["## 3. Sentences that are not true in some arm", ""] + summary
    out += ["", "## 4. Prompts", ""] + body
    return "\n".join(out) + "\n"


def flag_summary_and_body(groups):
    summary = []
    body = []
    for (layout, dataset, content_matched), arms in groups.items():
        body.append(f"### {group_title(layout, dataset, content_matched)}")
        body.append("")
        body.append("Arms: " + ", ".join(arms))
        body.append("")
        for template, wording in TEMPLATE_WORDINGS.items():
            body.append(f"#### System prompts, template `{template}` (the same in every arm)")
            body.append("")
            for agent, prompt in system_prompts(layout, dataset, wording):
                body += [f"**{agent}**", "", fence(prompt)]
            flags = check_group(layout, dataset, wording, arms)
            lines = flag_lines(flags, layout)
            body += ["Truth check of the receiver prompts:", ""] + (lines or ["- no sentence is false in any arm of this group"]) + [""]
            if has_flags(flags):
                summary.append(f"- {group_title(layout, dataset, content_matched)}, `{template}`: "
                               f"{len(flags['false']) + len(flags['known_false'])} flagged sentence(s), see section 4")
        channels = [channel_of(arm, content_matched) for arm in arms]
        for channel in ("cache", "text"):
            if channel not in channels:
                continue
            title = "User messages" + (" of the text channel" if channel == "text" else "")
            body += [f"#### {title}", ""]
            for agent, user in users_for(layout, dataset, channel):
                body += [f"**{agent}**", "", fence(user)]
        body += ["#### What the relay puts in front of the receivers", "", "| arm | relayed content |", "|---|---|"]
        for arm in arms:
            body.append(f"| {arm} | {relay_text(layout, dataset, arm, content_matched)} |")
        body.append("")
    if not summary:
        summary = ["- none"]
    return summary, body


# ── LaTeX ───────────────────────────────────────────────────────────────────────────────────────────────────────

def verbatim(text):
    return "\\begin{Verbatim}[breaklines=true,fontsize=\\footnotesize]\n" + text + "\n\\end{Verbatim}\n"


def tex_escape(text):
    for old, new in (("\\", "\\textbackslash{}"), ("_", "\\_"), ("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("$", "\\$"),
                     ("{", "\\{"), ("}", "\\}")):
        text = text.replace(old, new)
    return text.replace("\\textbackslash\\{\\}", "\\textbackslash{}")


def build_latex(matrix, frozen_dir, loader=load_cached_tokenizer):
    groups = group_cells(matrix)
    out = ["% Generated by scripts/export_prompts.py. Needs \\usepackage{fancyvrb}.", "\\section{Prompts appendix}", "",
           "\\subsection{Generation settings}", "\\begin{itemize}"]
    for setting, value, source in generation_settings(matrix, frozen_dir):
        out.append(f"\\item \\textbf{{{tex_escape(setting)}}}: {tex_escape(value)}")
    out += ["\\end{itemize}", "", "\\subsection{Chat templates}", "\\begin{itemize}"]
    for row in chat_template_rows(models_in(matrix), loader):
        out.append(f"\\item {tex_escape(row['model'])}: {tex_escape(row['template'])} (template hash {tex_escape(str(row['hash']))})")
    out += ["\\end{itemize}", "", "\\subsection{Prompts}"]
    for (layout, dataset, content_matched), arms in groups.items():
        out.append(f"\\subsubsection{{{tex_escape(group_title(layout, dataset, content_matched))}}}")
        out.append("Arms: " + tex_escape(", ".join(arms)) + ".\n")
        for template, wording in TEMPLATE_WORDINGS.items():
            out.append(f"\\paragraph{{System prompts, template {tex_escape(template)} (the same in every arm).}}")
            for agent, prompt in system_prompts(layout, dataset, wording):
                out += [f"\\textbf{{{tex_escape(agent)}}}", verbatim(prompt)]
            lines = flag_lines(check_group(layout, dataset, wording, arms), layout)
            if lines:
                out += ["\\textbf{Truth check.}", "\\begin{itemize}"]
                out += [f"\\item {tex_escape(line[2:])}" for line in lines]
                out.append("\\end{itemize}")
        channels = [channel_of(arm, content_matched) for arm in arms]
        for channel in ("cache", "text"):
            if channel not in channels:
                continue
            out.append("\\paragraph{User messages" + (" of the text channel" if channel == "text" else "") + ".}")
            for agent, user in users_for(layout, dataset, channel):
                out += [f"\\textbf{{{tex_escape(agent)}}}", verbatim(user)]
        out.append("\\paragraph{What the relay puts in front of the receivers.}\n\\begin{itemize}")
        for arm in arms:
            out.append(f"\\item {tex_escape(arm)}: {tex_escape(relay_text(layout, dataset, arm, content_matched))}")
        out.append("\\end{itemize}\n")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", default=os.path.join(ROOT, "configs", "matrix.yaml"))
    parser.add_argument("--frozen_dir", default=os.path.join(ROOT, "configs", "frozen"))
    parser.add_argument("--out_md", default=os.path.join(ROOT, "docs", "prompts_appendix.md"))
    parser.add_argument("--out_tex", default=os.path.join(ROOT, "docs", "prompts_appendix.tex"))
    parser.add_argument("--no_tokenizers", action="store_true", help="do not read tokenizers from the local cache")
    args = parser.parse_args()

    with open(args.matrix) as f:
        matrix = yaml.safe_load(f)
    loader = None if args.no_tokenizers else load_cached_tokenizer
    with open(args.out_md, "w", newline="\n") as f:
        f.write(build_markdown(matrix, args.frozen_dir, loader))
    with open(args.out_tex, "w", newline="\n") as f:
        f.write(build_latex(matrix, args.frozen_dir, loader))
    print("wrote", args.out_md)
    print("wrote", args.out_tex)
    for key, arms in group_cells(matrix).items():
        for template, wording in TEMPLATE_WORDINGS.items():
            flags = check_group(key[0], key[1], wording, arms)
            if has_flags(flags):
                print(f"FLAG {group_title(*key)} {template}: " + "; ".join(
                    f"[{row['agent']}] \"{row['sentence'][:70]}...\"" for row in flags["false"] + flags["known_false"]))


if __name__ == "__main__":
    main()
