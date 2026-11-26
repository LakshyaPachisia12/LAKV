"""Exact decoding settings of the hidden chain and the RLM delegation runs (CPU only).

Writes logs/DECODING_SETTINGS.md (new file). Computed parts: per-arm decoding records from
each headline cell's run metadata (configs/headline_cells.json) and a check that they match
across arms; each model's own generation_config; the rendered chat template per model; the
RLM constants read from lakv/rlm_repl_kv.py; the RLM runs' recorded arguments. The notes on
which values take effect come from reading the code (file:line cited).

  python scripts/decoding_settings.py
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from harness.decoding import (  # noqa: E402
    bool_default,
    decoding_differences,
    int_default,
    pick_generation_config,
    repetition_penalty_literals,
)

MODELS = ["Qwen/Qwen2.5-7B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3", "Qwen/Qwen3-8B"]
RLM_RUNS = ["results/rlm_kv_check/run_20260916_203322", "results/rlm_kv_check/run_20261010_120819"]
RLM_LM_ARCHIVE_MEMBER = "results/rlm_lm/run_20261117_104104/transcripts.json"


def chain_records(audit_logs_module) -> list:
    manifest = json.loads((REPO / "configs" / "headline_cells.json").read_text(encoding="utf-8"))
    cells = []
    for cell in manifest["cells"]:
        per_arm = {}
        files = {}
        for arm, spec in cell["arms"].items():
            loaded = audit_logs_module.load_arm(spec)
            decoding = (loaded.get("meta") or {}).get("decoding_per_config") or {}
            per_arm[arm] = decoding.get(spec["config"])
            files[arm] = spec["file"]
        cells.append({"name": cell["name"], "model": cell["model"], "per_arm": per_arm,
                      "differences": decoding_differences(per_arm), "files": files})
    return cells


def model_generation_configs() -> dict:
    from transformers import GenerationConfig
    out = {}
    for model in MODELS:
        out[model] = pick_generation_config(GenerationConfig.from_pretrained(model).to_dict())
    return out


def chat_templates() -> dict:
    from transformers import AutoTokenizer
    out = {}
    for model in MODELS:
        tok = AutoTokenizer.from_pretrained(model)
        rendered = tok.apply_chat_template(
            [{"role": "system", "content": "<SYSTEM>"}, {"role": "user", "content": "<USER>"}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        out[model] = {"rendered": rendered, "tokenizer_eos": tok.eos_token_id}
    return out


def rlm_constants() -> dict:
    source = (REPO / "lakv" / "rlm_repl_kv.py").read_text(encoding="utf-8")
    return {"max_turns": int_default(source, "max_turns"),
            "root_max_new_tokens": int_default(source, "root_max_new_tokens"),
            "child_max_new_tokens": int_default(source, "child_max_new_tokens"),
            "kv_decision_cue": bool_default(source, "kv_decision_cue"),
            "repetition_penalty_literals": repetition_penalty_literals(source)}


def rlm_run_args(timeout_audit_module) -> dict:
    out = {}
    for run in RLM_RUNS:
        data = json.loads((REPO / run / "transcripts.json").read_text(encoding="utf-8"))
        out[run] = data["args"]
    archive = timeout_audit_module.load_from_archive(timeout_audit_module.LM_ARCHIVE_DEFAULT, RLM_LM_ARCHIVE_MEMBER)
    out["s3_rlm_lm.tgz :: " + RLM_LM_ARCHIVE_MEMBER] = archive["args"]
    return out


def fmt_record(record) -> str:
    if record is None:
        return "**no record**"
    kwargs = record.get("generation_kwargs", {})
    return (f"do_sample={kwargs.get('do_sample')}, temperature={kwargs.get('temperature')}, "
            f"top_p={kwargs.get('top_p')}, num_beams={kwargs.get('num_beams')}, "
            f"repetition_penalty={kwargs.get('repetition_penalty')}, "
            f"max_new intermediate/final={record.get('intermediate_max_new_tokens')}/{record.get('final_max_new_tokens')}, "
            f"n_agents={record.get('n_agents')}, receiver_sees_passages={record.get('receiver_sees_passages')}")


STATIC_NOTES = """
## What actually takes effect (from the code)

### Hidden chain (`lakv/pipeline.py`, unchanged in its decode paths between the headline runs' commits)

| Agent | Decode path | do_sample | temperature / top_p / top_k | repetition_penalty: value and what it covers | Max new tokens | Stop tokens | Turns |
|---|---|---|---|---|---|---|---|
| Reasoner (agent 0), every arm | `model.generate(prompt)` (`_generate_intermediate_with_hidden`, no injected cache) | False | set but **inert** (greedy; HF warns "not valid ... ignored") | 1.05, over its prompt + generated tokens (HF processor sees all `input_ids`) | 512 | model `generation_config.eos_token_id` | 1 |
| Verifier (agent 1), real and length-matched wrong | one manual prime forward, first token by `_sample_next_token` (argmax), then `model.generate(input_ids=<first token>)` | False | inert | 1.05, but **first token unpenalized** and the rest penalized over **generated tokens only** (the receiver's prompt is not in `input_ids`) | 512 | first token: `_eos_ids` (generation_config eos plus tokenizer eos); rest: generation_config eos | 1 |
| Verifier (agent 1), none (dropped) | `model.generate(prompt)` (no injected cache) | False | inert | 1.05, over its **own prompt** + generated tokens | 512 | generation_config eos | 1 |
| Finalizer (agent 2), real and length-matched | same as the Verifier with a cache (`_generate`, position_offset 0 path) | False | inert | same as the Verifier with a cache | 512 | same | 1 |
| Finalizer (agent 2), none | `model.generate(prompt)` (`_generate`, no injection) | False | inert | 1.05 over its own prompt + generated tokens | 512 | generation_config eos | 1 |

- do_sample=False comes from `PipelineConfig.generation_kwargs` and is passed to every `generate()`
  call. It overrides the models' own `do_sample=True` (Qwen2.5, Qwen3). The manual
  `_sample_next_token` takes `argmax` when do_sample is False and never reads temperature or top_p.
- repetition_penalty=1.05 is passed explicitly, so it applies to all three models. That matches
  Qwen2.5's default, and Mistral and Qwen3 set none of their own.
- Chat template: `tokenizer.apply_chat_template([system, user], add_generation_prompt=True,
  enable_thinking=False)` per agent (`_agent_input_ids`). `enable_thinking=False` only changes Qwen3,
  which gets an empty `<think></think>` block (rendered below). Mistral's template has no system role,
  so the system prompt is merged into the user turn.
- Relayed cache: the sender's last sampled token (its end-of-turn token when it stops normally) is
  never fed back, so the receiver's context has no `<|im_end|>` before its own prompt (logs/AUDIT.md).
  The same holds in every arm that relays a cache.

### RLM delegation (`lakv/rlm_repl_kv.py`; decode lines unchanged between `fc4fe49` and HEAD)

| Agent | Decode path | do_sample | temperature / top_p / top_k | repetition_penalty: value and what it covers | Max new tokens | Stop | Turns |
|---|---|---|---|---|---|---|---|
| Root, every channel | manual loop `_generate_from_primed` (l. 340-365), `_sample_next_token` = argmax (l. 293-317) | greedy (hardcoded) | not used | 1.05 **hardcoded**, over every token the root generated in this session (all turns), not its prompt or the feedback text | 300 per turn | `_eos_ids`, or as soon as a closed ```python fence or a bare `final_answer(...)`/`llm_query(...)` call is decoded | up to 10 turns (`max_turns`); then `hit_max_turns=True` (timeout) |
| Sub-call (child), every channel | `model.generate(do_sample=False, repetition_penalty=1.05)` (l. 392-396) | False | model defaults present but inert | 1.05 over the child's own prompt + generated tokens | 200 | generation_config eos | 1 per `llm_query` call |

- Root chat template: applied once at session start ([RLM system prompt, "Question: ..."]). Later
  feedback (`[stdout]`, `[error]`, nudges) is tokenized as **raw text appended to the cache**
  (`_extend_text`), with no chat-template markers. Child: its own `apply_chat_template([child system,
  user text])` per call.

## Differences between arms

**Hidden chain.** The recorded decoding settings are identical across real, none and
length-matched wrong in every cell that has records (table above). The code path differs, and with
it the scope of the repetition penalty (rows above). With a cache, the receiver's first token is
unpenalized and later tokens are penalized over generated tokens only. With no cache, the receiver's
own prompt tokens are also penalized. This is the asymmetry `scripts/rep_penalty_rerun.py` (penalty
1.0) is built to remove. Its effect on accuracy is unmeasured.

**RLM delegation.** Budgets, penalty and stop rules are identical across channels. What the root
receives after a delegated call differs by channel, by design and beyond the cache itself:
- `text`: the child's decoded answer is appended as raw text `[stdout]\\n...` (l. 646). No turn marker.
- every `kv*` channel (real, zeroed, random, mismatched, length-matched, dropped): the spliced (or
  substituted, or for dropped no) cache, then the chat turn marker (e.g. `<|im_end|>\\n<|im_start|>assistant\\n`,
  l. 618), then, with `kv_decision_cue` on, the text "A sub-call's answer was just added to your
  context above. If you now have enough information to answer the question, call final_answer(...)
  instead of checking more passages." (l. 619-644). Under **dropped** this sentence is false, and under
  zeroed/random it points to corrupted content. The audit arms' prompts therefore assert content that is
  absent, the same issue reviewers raised for the chain (B2).
- `kv_decision_cue` was first committed in `ab9a49d` (2026-09-22). The 2026-09-16 run's arguments do not
  record it. The 2026-10-10 and 2026-11-17 runs record `no_kv_decision_cue: false` (cue on). That the
  2026-09-16 run also had it on is **inferred**, not recorded: its `kv` channel is reproduced exactly by
  the 2026-10-10 run on all 50 questions (logs/TIMEOUT_AUDIT.md), and the cue fires after every splice.
"""


def render(cells, gen_configs, templates, constants, run_args) -> str:
    lines = ["# Decoding settings (hidden chain and RLM delegation)", "",
             "Generated by `python scripts/decoding_settings.py`. Do not edit by hand.", "",
             "## Hidden chain: recorded per-arm settings (run metadata `decoding_per_config`)", ""]
    for cell in cells:
        lines.append(f"### {cell['name']}")
        lines.append("")
        lines.append("| Arm | Recorded settings |")
        lines.append("|---|---|")
        for arm, record in cell["per_arm"].items():
            lines.append(f"| {arm} | {fmt_record(record)} |")
        diffs = cell["differences"]
        lines.append("")
        lines.append(f"Differences between arms (ignoring audit_mode): {diffs if diffs else 'none'}")
        lines.append("")
    lines += ["## Models' own generation_config (merged by `generate()`, overridden by explicit arguments)", "",
              "| Model | do_sample | temperature | top_p | top_k | repetition_penalty | eos_token_id |",
              "|---|---|---|---|---|---|---|"]
    for model, cfg in gen_configs.items():
        lines.append(f"| {model} | {cfg['do_sample']} | {cfg['temperature']} | {cfg['top_p']} | {cfg['top_k']} | "
                     f"{cfg['repetition_penalty']} | {cfg['eos_token_id']} |")
    lines += ["", "## Chat template, rendered for [system, user] with add_generation_prompt=True, enable_thinking=False", ""]
    for model, info in templates.items():
        lines.append(f"- {model} (tokenizer eos {info['tokenizer_eos']}): `{info['rendered']!r}`")
    lines += ["", "## RLM constants read from lakv/rlm_repl_kv.py", "",
              f"- {constants}", "", "## RLM runs: recorded arguments", ""]
    for run, args in run_args.items():
        lines.append(f"- `{run}`: {args}")
    lines.append(STATIC_NOTES)
    return "\n".join(lines)


def main():
    import audit_logs
    import timeout_audit
    out = REPO / "logs" / "DECODING_SETTINGS.md"
    if out.exists():
        raise SystemExit(f"{out} exists; not overwriting")
    text = render(chain_records(audit_logs), model_generation_configs(), chat_templates(),
                  rlm_constants(), rlm_run_args(timeout_audit))
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
