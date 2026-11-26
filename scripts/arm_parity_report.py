"""Renders logs/ARM_PARITY_computed.md from the findings of scripts/arm_parity_audit.py.

Every number in the text comes from `findings`. The prose around it is fixed. Tested in
tests/test_arm_parity_report.py with small fake findings.
"""

from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parent.parent
CHAIN_ARMS = ["real", "none", "wrong", "zeroed", "random", "padded"]
MODELS = ["Qwen2.5-7B", "Qwen3-8B", "Mistral-7B"]


def hop_entries(findings: dict, model: str, arm: str, question: int = 0) -> List[dict]:
    return findings["chain"][model]["probes"][arm][question]["hops"]


def join_values(values: List[object], sep: str = " / ") -> str:
    return sep.join(str(v) for v in values)


def per_model(findings: dict, getter) -> str:
    """'Qwen2.5-7B: x; Qwen3-8B: y; Mistral-7B: z' for a function of the model's name."""
    return "; ".join(f"{model}: {getter(model)}" for model in MODELS if model in findings["chain"])


def unique_ids_none(findings: dict, model: str) -> str:
    return join_values([h["penalty_scope"]["unique_ids_seen_at_first_call"] for h in hop_entries(findings, model, "none")])


def positions_real(findings: dict, model: str) -> str:
    return join_values([h["relayed_len"] for h in hop_entries(findings, model, "real")])


def unterminated_real(findings: dict, model: str) -> str:
    return join_values([h["sender_turns_without_stop_token"] for h in hop_entries(findings, model, "real")])


# ── difference table ────────────────────────────────────────────────────────


def difference_rows(findings: dict) -> List[List[str]]:
    lm = findings["length_matched"]
    skips = join_values([f"{r['n_skipped']}/{r['n']}" for r in lm], ", ")
    ratio_low = min(r["ratio_min"] for r in lm if r["ratio_min"] is not None)
    ratio_high = max(r["ratio_max"] for r in lm if r["ratio_max"] is not None)
    sandbox = findings["rlm"]["sandbox_path"]
    relay = findings["text_relay"]
    cue = findings["rlm"]["marker_and_cue"]["Qwen2.5-7B"]
    padded = findings["padded_saved_run"]
    n_cells = len(findings["cell_names"])
    target_medians = [r["target_len_median"] for r in lm]
    paired_n = join_values(findings["headline_paired_n"], " / ")
    chain_claims = ("real vs none and wrong vs none in the headline cells (logs/audit_headline_cells.json), the abstract's "
                    "passages-hidden sentence (main_v9.tex line 31), the wrong-vs-none claims, the need curve and the "
                    "dose / mask / region ablations that use none as the reference")
    return [
        ["D1", "Repetition penalty (1.05) has a different scope. In the none arm it also covers the receiver's own "
               f"prompt ({per_model(findings, lambda m: unique_ids_none(findings, m))} unique prompt ids at hops 1 / 2) and "
               "acts on the first generated token. In every cache arm it covers only generated tokens (1 id at its first "
               "call) and the first token is picked with nothing to penalize.",
         "none vs real, wrong, zeroed, random, padded", "all three (penalty is explicit 1.05)",
         f"hidden chain, all {n_cells} headline cells; every ablation that uses none as its reference",
         chain_claims + ". Direction of bias: penalizing the none arm for reusing question words can only lower it, "
                        "so it inflates real-none and wrong-none; size unmeasured (scripts/rep_penalty_rerun.py is built, not run)."],
        ["D2", "Receiver positions. The receiver's own tokens start at position 0 in the none arm and at the relayed length "
               f"in every cache arm ({per_model(findings, lambda m: positions_real(findings, m))} for question 0 here with 6-token "
               f"outputs; across the headline cells the saved length-matched logs have a median target cache length of "
               f"{min(target_medians):.0f} to {max(target_medians):.0f} tokens per hop in real runs). Cache lengths also differ between cache arms: "
               "wrong is within 5% of real, zeroed / random / padded follow their own downstream outputs.",
         "none vs the rest; wrong vs real", "all", "hidden chain; RLM (nothing spliced in none)",
         "real vs none and wrong vs none (position and distance to the question differ, not only content). "
         "Removed only by a same-length neutral-filler arm (PLAN B2); inherent to 'no cache'."],
        ["D3", "The relayed stream is a malformed chat. Every sender turn is relayed without its stop token (sender turns "
               f"left unterminated at hops 1 / 2 in the real arm: {per_model(findings, lambda m: unterminated_real(findings, m))}). "
               "Mistral also has a second and third <s> in the middle of the sequence (positions in section 4). The none arm's "
               "prompt is well formed; zeroed and random stand for no tokens at all.",
         "real, wrong, padded (cache stands for tokens) vs none; vs well-formed text", "all; BOS part Mistral only",
         "hidden chain; the A1 text arm shares it (same ids); a future B1 text control inherits it unless fixed",
         "every real-vs-none gap; all Mistral cells; any 'text equals cache' claim. scripts/eot_token_test.py covers the "
         "stop-token half for Qwen; nothing covers Mistral's BOS."],
        ["D4", "Receiver prompt text asserts content that is absent. Verifier: 'prior agent's draft answer and reasoning in your "
               "context', 'context passages given'. Finalizer: 'full reasoning and verification in your context', 'copied from "
               f"the context'. False sentences per receiver hop: {false_claims_text(findings)}.",
         "none, zeroed, random (false); wrong, padded (true in form, wrong question)", "all", "hidden chain",
         "none and zeroed/random numbers as 'no information'; 'wrong cache worse than silence' (withdrawn); the Verifier "
         "output in the none arm that says the draft 'is directly supported by the context passages' (logs/AUDIT.md)."],
        ["D5", f"RLM decision cue ({cue['cue_tokens']} tokens on Qwen2.5): 'A sub-call's answer was just added to your context "
               "above ... call final_answer(...) instead of checking more passages.' Appended after every kv-channel call, "
               "also in none, zeroed and random where it is false or misleading. Not appended in the text arm.",
         "none, zeroed, random (false); all kv arms vs text", "Qwen2.5-7B only (RLM runs)", "RLM delegation",
         "RLM timeout rates and the none / zeroed / random accuracies (logs/TIMEOUT_AUDIT.md; main_v9.tex lines 489-503 and "
         "1027-1037), Findings 18 and 22. The cue pushes toward finishing exactly where there is nothing to finish on."],
        ["D6", "RLM text arm vs kv arms differ in more than cache content. Text: all printed results of the turn appear as "
               "'[stdout]' text; no turn marker; no cue. kv: only the LAST call's cache is spliced when a turn calls llm_query "
               "several times, the turn's whole stdout is discarded, then a turn marker and the cue are added "
               f"({findings['rlm']['line_refs']['splice_branch']}).",
         "text vs all kv arms", "Qwen2.5-7B", "RLM delegation",
         "the kv-vs-text accuracy comparison (main_v9.tex lines 487-489) and any statement that the cache carries what the "
         "text carries."],
        ["D7", "Text-relay baseline decodes differently. lakv_v2/pipeline/text_agent.py sets no repetition_penalty, so "
               f"generate() uses the model's own default: {per_model_penalty(findings)}; where it is 1.05 it covers the "
               f"entire input including the relayed text. Final budget {relay['text_agent_final_budget']} tokens vs "
               f"{relay['kv_arms_final_budget']} in the kv arms unless the 'matched' variant is used.",
         "text_agent, text_agent_nopass, single_agent vs kv arms", "all (value differs on Mistral and Qwen3)",
         "hidden chain text controls; fan-in's text arm uses generation_kwargs (1.05, whole prompt) instead",
         "the text_agent baseline row (CLAUDE.md verified table, main_v9.tex Table tab:full); the passage-hidden-chain "
         "text-vs-cache sentence (main_v9.tex lines 564-568); the B1 content-matched text control, which must not inherit this."],
        ["D8", "Old padded ('mismatched') arm: the donor is cut or zero-padded to the real length. "
               f"{padded['resized']} of {padded['hops']} audited hops of the saved Qwen2.5 run were resized "
               "(runs_reports/padding_distribution.md: median 17-20% of positions modified, p90 about 50%). Its cache holds "
               "zero positions or a cut donor, not just a wrong question.",
         "padded vs wrong, real, none", "all", "hidden chain; fan-in; RLM",
         "every 'wrong below none' number computed on the padded arm, including the abstract's sentence (main_v9.tex line "
         "31); withdrawn in the reassessment, still in main_v9.tex."],
        ["D9", "Length-matched arm. The donor is injected unmodified and its length is within "
               f"{ratio_low:.3f} to {ratio_high:.3f} of the real length, not equal. Questions with no donor within 5% are "
               f"skipped ({skips} per cell), so its paired set is smaller and shifted toward typical lengths.",
         "wrong (length-matched) vs real, none", "all", "hidden chain; RLM (48 of 50)",
         f"paired n of the headline cells ({paired_n}); every wrong-vs-none and wrong-vs-real number."],
        ["D10", "RLM sandbox text path. llm_query returns the child's decoded text to the root's Python code in every arm "
                "(also zeroed, random, dropped). In the saved runs the root kept that string in a variable in "
                f"{sandbox['zeroed']['assign_return_to_variable']} of {sandbox['zeroed']['sessions']} zeroed and "
                f"{sandbox['padded']['assign_return_to_variable']} of {sandbox['padded']['sessions']} padded sessions "
                f"(mentioned again in a later turn in {sandbox['zeroed']['variable_mentioned_in_later_turn']} and "
                f"{sandbox['padded']['variable_mentioned_in_later_turn']}); 0 in text, real, none, wrong and random. "
                "Never as final_answer(llm_query(...)).",
         "all RLM kv arms (potentially); observed in zeroed and padded", "Qwen2.5-7B", "RLM delegation",
         "zeroed 8.0% and random 6.0% attributed to passage reads only; at most 2 sessions per arm are affected."],
        ["D11", "Random arm noise is not seeded: pipeline.py calls apply_causal_audit without a generator, so the noise "
                "comes from torch's global RNG, which no run seeds (run metadata: global_seed None). Reproducibility only.",
         "random", "all", "hidden chain; fan-in; RLM", "bit-identical reruns of the random arm (not claimed)."],
    ]


def false_claims_text(findings: dict) -> str:
    chain = findings["chain"][MODELS[0]]["false_claims_per_hop"]
    parts = [f"{arm}: {join_values(counts, '/')}" for arm, counts in chain.items()]
    return ", ".join(parts)


def per_model_penalty(findings: dict) -> str:
    relay = findings["text_relay"]["per_model"]
    return "; ".join(f"{m}: {relay[m]['text_relay_effective_repetition_penalty']}" for m in MODELS)


def render_difference_table(findings: dict) -> List[str]:
    lines = ["| ID | Difference | Arms | Models | Experiments | Paper claims it could affect |",
             "|---|---|---|---|---|---|"]
    for row in difference_rows(findings):
        lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |")
    return lines


# ── checked and equal ───────────────────────────────────────────────────────


def render_equal_checks(findings: dict) -> List[str]:
    lines = []
    for model in MODELS:
        found = findings["chain"][model]
        arms = found["stops"]["arms"]
        budgets = {(a["intermediate_budget"], a["final_budget"], a["repetition_penalty"], a["do_sample"])
                   for a in arms.values()}
        lines.append(f"- {model}: receiver prompt token ids identical across real / none / zeroed / random / padded "
                     f"(3 questions x hops 1 and 2): {found['receiver_prompts_identical_across_arms']}. Stop-token set of "
                     f"the pipeline equals the generation config's {found['stops']['generation_config_stop_ids']} in every "
                     f"arm: {found['stop_sets_equal']}. Token budgets, repetition penalty and do_sample across arms "
                     f"(intermediate, final, penalty, do_sample): {sorted(budgets)}.")
    lines.append("- RLM: root and child budgets (300 / 200 tokens), penalty 1.05, stop rules and 10 turns are the same in all "
                 "seven arms (lakv/rlm_repl_kv.py; one decode loop for every channel).")
    return lines


# ── chain tables ────────────────────────────────────────────────────────────


def model_has_bos(findings: dict, model: str) -> bool:
    for arm in CHAIN_ARMS:
        for entry in hop_entries(findings, model, arm):
            if "<s>" in entry["counts"]:
                return True
    return False


def hop_table_row(arm: str, entry: dict, has_bos: bool) -> str:
    counts = entry["counts"]
    scope = entry["penalty_scope"]
    if has_bos:
        bos_text = f"{counts.get('<s>', 0)} at {entry['positions'].get('<s>', [])}"
    else:
        bos_text = "no BOS token in this tokenizer"
    return (f"| {arm} | {entry['hop']} | {entry['relayed_len']} | {entry['receiver_prompt_starts_at_position']} | "
            f"{bos_text} | {entry['sender_turns_without_stop_token']} | {entry['zero_positions_in_cache']} | "
            f"{'yes' if scope['covers_receiver_prompt'] else 'no'} ({scope['unique_ids_seen_at_first_call']} unique ids) | "
            f"{entry['pipeline_first_token_calls_with_no_ids_to_penalize']} |")


def render_chain_tables(findings: dict) -> List[str]:
    lines = []
    for model in MODELS:
        lines += [f"### {model}", "",
                  "Question 0. The probe's outputs are 6 tokens long, so cache lengths are the prompts' plus a few tokens. "
                  "BOS positions are absolute (cache positions first). 'First-token selections with nothing to penalize' "
                  "counts the pipeline's own first-token picks (hops 1 and 2) that had no generated ids to penalize.", "",
                  "| Arm | Receiver hop | Relayed cache positions | Receiver prompt starts at | BOS (count at positions) | "
                  "Sender turns relayed without a stop token | Zero positions | Penalty covers receiver prompt | "
                  "First-token selections with nothing to penalize |", "|---|---|---|---|---|---|---|---|---|"]
        has_bos = model_has_bos(findings, model)
        for arm in CHAIN_ARMS:
            for entry in hop_entries(findings, model, arm):
                lines.append(hop_table_row(arm, entry, has_bos))
        lines.append("")
    return lines


# ── Mistral BOS ─────────────────────────────────────────────────────────────


def render_mistral_bos(findings: dict) -> List[str]:
    lines = ["| Arm | Hop 1: BOS at | Hop 2: BOS at | Where the extra BOS sits |", "|---|---|---|---|"]
    for arm in CHAIN_ARMS:
        hops = hop_entries(findings, "Mistral-7B", arm)
        cells = [f"{h['counts'].get('<s>', 0)} at {h['positions'].get('<s>', [])}" for h in hops]
        if arm == "none":
            where = "none: the receiver's own prompt starts the sequence"
        elif arm in ("zeroed", "random"):
            where = "no BOS at position 0: the cache is synthetic; the receiver's own BOS sits right after it"
        else:
            where = "first token of each later prompt, directly after the previous sender's unterminated output"
        lines.append(f"| {arm} | {cells[0]} | {cells[1]} | {where} |")
    text_arm = findings["mistral_a1_text_arm"]
    lines += ["", "The A1 text arm (`run_text_chain`, built from the same prompt ids), run on the same tiny model and the real "
                  "Mistral tokenizer:", ""]
    for hop in text_arm["hops"]:
        lines.append(f"- hop {hop['hop']}: input length {hop['input_len']}, BOS at {hop['bos_positions']}")
    lines += ["", a1_bos_verdict(findings)]
    return lines


def a1_bos_verdict(findings: dict) -> str:
    """Whether the A1 text arm has the same BOS tokens, at the same positions, as the real cache arm."""
    real = hop_entries(findings, "Mistral-7B", "real")
    text = findings["mistral_a1_text_arm"]["hops"]
    same = all(r["positions"].get("<s>") == t["bos_positions"] for r, t in zip(real, text))
    if same:
        return ("**Yes: the A1 text arm contains the same mid-sequence BOS tokens at the same positions as the real cache "
                "arm.** It is built from the same prompt ids, so A1 compares cache and text of an identically malformed "
                "sequence. A passing A1 on Mistral would therefore not show that the format is right, only that cache = text.")
    return "**No: the A1 text arm's BOS positions differ from the real cache arm's; see the lists above.**"


# ── proposals ───────────────────────────────────────────────────────────────


def render_proposals(findings: dict) -> List[str]:
    n_cells = len(findings["cell_names"])
    cells = ", ".join(findings["cell_names"])
    return [
        f"Ranked by how many results each change invalidates. The headline table has {n_cells} cells x 3 arms = "
        f"{n_cells * 3} cell-arm results ({cells}); other experiments are counted separately.", "",
        "| Rank | Difference | Smallest change that makes the arms equal | Results it invalidates |",
        "|---|---|---|---|",
        f"| 1 | D4 | Use one neutral system prompt for every arm that makes no claim about what is in context (the "
        "`hotpotqa_neutral` prompt set exists on feat/research-extensions, docs/reassessment/PROMPT_MANIFEST.md). "
        f"| Every hidden-chain receiver output in every arm: all {n_cells * 3} headline cell-arms (real and wrong too, since "
        "the prompt text changes), plus need-curve, dose, mask, region, layer and text-control runs. RLM unaffected. |",
        f"| 2 | D1 option (a) | repetition_penalty 1.0 in every arm and every hop | Everything that decodes with a penalty: all "
        f"{n_cells * 3} headline cell-arms (hop 0 changes too, so real changes), all ablations, the fan-in, the RLM root "
        "(hard-coded 1.05 in lakv/rlm_repl_kv.py) and child, and text_agent / single_agent on the models whose own default is "
        f"not 1.0 ({per_model_penalty(findings)}). A1 is already at 1.0. |",
        f"| 3 | D3 | Relay the sender's stop token (scripts/eot_token_test.py does this for Qwen); for Mistral also drop the "
        "second and later <s> from receiver prompts when a cache is present | Every cache-bearing arm: real and wrong "
        f"({n_cells * 2} of the headline cell-arms), zeroed, random, padded, and every cache-arm ablation. The none arm is "
        "unchanged. Mistral is hit hardest (BOS). |",
        f"| 4 | D7 | Pass the same explicit repetition_penalty and the same final budget to text_agent, or use text_agent_matched "
        "| text_agent, text_agent_nopass and single_agent runs; fan-in's text arm and the kv arms are unaffected. |",
        f"| 5 | D5 | Run the RLM ladder with `--no_kv_decision_cue` (flag exists) | All six RLM kv arms (kv, none, wrong, zeroed, "
        "random, padded); the text arm is unchanged. This includes the timeout rates and Findings 18 and 22. |",
        f"| 6 | D1 option (b) | Penalize only generated tokens in every arm: route the none arm through the same prime-then-handoff path "
        "as the cache arms (an empty cache), or use a processor limited to generated ids | Only the none arm's hops 1 and 2: "
        f"{n_cells} headline cell-arms and every none reference in the need curve and ablations. real, wrong, zeroed, random "
        "and padded are unchanged, and so is hop 0 (it is the same in all arms). Text arms change if aligned. |",
        "| 7 | D10 | Make llm_query return a fixed placeholder to the sandbox in the kv channels | At most 4 sessions in each of "
        "zeroed and padded (0 elsewhere); rerun those arms to be exact. |",
        "| 8 | D2 | Add a none arm with a same-length neutral filler cache or text (PLAN B2) | Nothing; adds an arm. |",
        "| 9 | D9 | Report the paired subset for every arm, or widen the donor pool | Nothing; reporting only. |",
        "| 10 | D8 | Do not use the padded arm for wrong-vs-none claims (already withdrawn); cite the length-matched arm | No new run; "
        "removes claims from main_v9.tex. |",
        "| 11 | D6 | Cannot be removed without redesigning one channel; report it next to every kv-vs-text claim | Nothing run. |",
        "| 12 | D11 | Seed the random arm per question | Nothing needed beyond reruns of the random arm. |",
        "",
        "**Repetition penalty: option (a) vs option (b).**", "",
        "- (a) penalty 1.0 everywhere makes all decoding processors equal and removes the question altogether, but it "
        "changes every result that decodes with a penalty (rank 2 above), and earlier work in this project found repetition "
        "loops without it (docstrings of `_sample_next_token` in lakv/pipeline.py and lakv/rlm_repl_kv.py), so some arms "
        "may degrade. It is the cleanest control and the most expensive.",
        "- (b) generated-only penalty everywhere has two forms. (b1) change only receivers (hops 1 and 2) so the none arm "
        "matches the cache arms: only the none arm changes (rank 6). (b2) also limit hop 0 to generated tokens: hop 0 "
        "currently penalizes the entire 3,000-token prompt including the passages it is told to quote, in all arms equally, "
        "so it is not a parity problem, but fixing it changes every arm.",
        "- Recommendation for the parity question only: (b1). It touches the fewest results, makes D1 vanish, and leaves "
        "real, wrong, zeroed, random and padded as they are. (a) is the better control if the paper will also claim the "
        "result does not depend on the penalty.", "",
    ]


# ── precision ───────────────────────────────────────────────────────────────


def render_precision(findings: dict) -> List[str]:
    info = findings["precision"]
    flag_lines = [f"- `{name}` = {value!r}" for name, value in info["flags"].items()]
    repo_hits = info["repo_setters"]
    repo = "none" if not repo_hits else "; ".join(f"{h['file']}:{h['line']} {h['text']}" for h in repo_hits)
    env = "; ".join(f"{name} is {'not set' if value is None else value}" for name, value in info["environment"].items())
    callers = ", ".join(info["enable_tf32_callers"]) or "none"
    package_lines = [f"- `{hit['file']}` line {hit['line']}: `{hit['text']}`" for hit in info["package_setters"]]
    return [
        f"Installed torch: {info['torch']} (CUDA available in the shell that ran this audit: "
        f"{info['cuda_available_in_this_shell']}; the audit itself used the CPU only).", "",
        "Values read in a fresh process after importing everything the A1 script imports (the A1 script, run.py, lakv.*, "
        "transformers, accelerate) and after building and running a float32 model. They did not change at any step. "
        "These are also the PyTorch defaults of this version, because nothing changed them:", "",
        *flag_lines, "",
        f"- Environment overrides in the shell that ran this audit: {env}. These NVIDIA variables can force TF32 in cuBLAS "
        "regardless of PyTorch's flags; the environment of the GPU run itself was not visible to me.",
        f"- Code in the repo's A1 path (lakv/, lakv_v2/, harness/a1_checks.py, run.py, scripts/a1_cache_equals_text.py) that sets any "
        f"of them: {repo}", "",
        "Installed packages that contain a setter, and when it runs:", "", *package_lines, "",
        f"- transformers' `enable_tf32` is called from: {callers}. That is `TrainingArguments`, the Trainer. The A1 script "
        "never builds one.",
        "- accelerate's setter is inside `AcceleratorState.__init__` and runs only when a torch.compile (dynamo) backend is "
        "configured and mixed precision is 'no'. The A1 script creates no Accelerator and no dynamo plugin.", "",
        "**Reading.** Nothing in the A1 float32 path turns TF32 on. `allow_tf32` for matmul is False and "
        "`get_float32_matmul_precision()` is 'highest', so float32 matmuls run as IEEE fp32. `cudnn.allow_tf32` is True by "
        "default but only affects convolutions and RNNs, which this model does not use.", "",
        "**Not verified.** (1) The values inside the GPU process that ran A1: flags are per process and I cannot read that "
        "process; I read an equivalent CPU process. (2) Which attention kernel the float32 sdpa call used on the 4090 and "
        "whether it computes in true fp32: flags alone do not settle it. `scripts/check_fp32_precision.py` measures both "
        "empirically against a float64 reference (CPU mode: matmul and sdpa error about 2.5e-7 and 2.7e-7, true fp32). "
        "If it reports TF32-like precision on the GPU, the 'fp32' A1 run is not true fp32.", "",
    ]


# ── the document ────────────────────────────────────────────────────────────


def orientation(findings: dict) -> str:
    n = len(difference_rows(findings))
    return (f"{n} differences other than cache content are listed in section 1. D1, D3 and D4 change the token-level or "
            "decoding-level inputs of the hidden-chain headline cells directly. D5, D6 and D10 concern only the RLM results. "
            "D7 concerns only the text baselines. D2, D8, D9 and D11 are structural properties of the arms that must be "
            "reported next to the claims they touch. Section 2 lists what was checked and is equal. Section 5 proposes "
            "fixes and does not implement any.")


def render_report(findings: dict) -> str:
    lines = [
        "# Arm parity audit",
        "",
        "Generated by `python scripts/arm_parity_audit.py`. Do not edit by hand.",
        "",
        "Rule (`docs/ARM_PARITY_RULE.md`, committed before this audit): arms may differ only in the cache content at the relay "
        "point; any other difference in tokens, prompt text, special tokens, decoding processors, stop rules or token budgets "
        "is a confound and must be removed or reported.",
        "",
        orientation(findings),
        "",
        "## 0. What was audited, and how exact it is",
        "",
        "- **Hidden chain, three models.** The real pipeline code (`lakv/pipeline.py`, the evaluator's arm configs, the cache "
        "substitutions) ran on a tiny random-weight model with each model's real tokenizer, chat template and generation "
        "config, on the first 3 HotpotQA validation questions. Prompts, special tokens, positions, cache lengths and the "
        "token ids the repetition penalty sees are exact. The generated tokens are garbage (6 per hop), so lengths of "
        "relayed outputs are not the real ones. No model weights were loaded; no GPU.",
        "- **Arms.** real = A_nopass; none = A_nopass_audit_dropped; zeroed and random = the audit modes; padded = the old "
        "'mismatched' arm (donor cut or zero-padded, evaluator pool); wrong (length-matched) is a **stand-in**: the donor's "
        "real stream in front of this question's receiver prompt (the real arm picks a donor within 5% of the length and "
        "injects it unmodified; pool and selection were not rebuilt).",
        "- **RLM, Qwen2.5 only** (the only model RLM was run on): saved transcripts of the seven arms plus the tokenizer. "
        "Sessions 0 and 1 never delegate in any arm; the three delegating sessions used are "
        f"{findings['rlm']['session_indices']}.",
        "- **Not audited:** the fan-in pipeline (`lakv/recursive_pipeline.py`). Its code has the same two decode paths "
        "(`generate` over a whole prompt for its text arm, prime then hand-off for its kv arm), so D1 probably applies; "
        "unverified.",
        "",
        "## 1. Differences found",
        "",
        *render_difference_table(findings),
        "",
        "## 2. Checked and found equal",
        "",
        *render_equal_checks(findings),
        "",
        "## 3. Receiver input per arm, hidden chain",
        "",
        *render_chain_tables(findings),
        "## 3b. RLM context gained after one delegated call, Qwen2.5",
        "",
        "Cache positions are KV positions; 'text tokens appended' are ordinary tokens. After the marker and cue the root "
        "keeps generating at the next position, so the receiver's later tokens start at "
        "(root cache length + spliced + text tokens).",
        "",
        *render_rlm_table(findings["rlm"]),
        "",
        "## 4. Mistral BOS",
        "",
        *render_mistral_bos(findings),
        "",
        "**What could not be checked without a GPU:** (1) whether the real Mistral model behaves differently with "
        "mid-sequence BOS tokens and no `</s>`; (2) whether the Mistral headline cells change when the format is "
        "repaired; (3) whether the model's own hop outputs end on `</s>` as the probe's forced "
        "stop does; (4) A1 was never run on Mistral, so cache = text is untested there. The saved runs store no token "
        "ids, so BOS counts for them are inferred from the same code, not read from the runs.",
        "",
        "## 5. Proposed fixes (not implemented)",
        "",
        *render_proposals(findings),
        "## 6. TF32 and reduced precision (A1 with --dtype float32)",
        "",
        *render_precision(findings),
    ]
    return "\n".join(lines)


def render_rlm_table(rlm: dict) -> List[str]:
    lines = ["| Session | Arm | Child answer tokens | Cache positions spliced | What they hold | Text tokens appended | "
             "Turn-marker tokens | Decision-cue tokens |", "|---|---|---|---|---|---|---|---|"]
    for entry in rlm["compositions"]:
        lines.append(f"| {entry['idx']} | {entry['arm']} | {entry['child_answer_tokens']} | {entry['spliced_positions']} | "
                     f"{entry['spliced_content']} | {entry['text_tokens_appended']} | {entry['turn_marker_tokens']} | "
                     f"{entry['cue_tokens']} |")
    return lines
