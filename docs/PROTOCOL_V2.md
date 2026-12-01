# Protocol v2

Decisions of 2026-11-26, taken after `logs/ARM_PARITY.md` and written down before any of them is implemented. They
apply the rule in `docs/ARM_PARITY_RULE.md`: arms may differ only in the cache content at the relay point. Decision
labels D1 to D11 are the difference labels of `logs/ARM_PARITY.md`. This file records decisions, not results. It was
amended once, the same day, with the rulings that settle the open points of its first version.

The repetition-penalty rerun and the end-of-turn token test (`logs/GPU_RUN_PLAN.md`) are independent of this protocol
and run on the v1 code, from the frozen worktree `gpu-rerun`.

## 1. Switches

Every fix has its own switch. `--protocol v2` turns on the bundle. The default is `--protocol v1`: every switch off,
and the pipeline behaves byte for byte as before (a golden-file test proves it on fixed inputs). Each switch is a
boolean that can also be set on its own with v1 or switched off with v2, so a pilot can run one fix alone, cumulatively,
or the whole bundle with one fix off.

| Switch | Decision | Off (v1) | In the v2 bundle |
|---|---|---|---|
| `--fix_d3` | D3 | the sender's last sampled token and its stop token are not relayed; later prompts keep their BOS | on |
| `--fix_d1_receivers` (also `--fix_d1_receiver`) | D1, hops 1 and 2 | legacy penalty scope | on |
| `--fix_d1_hop0` | D1, hop 0 | legacy penalty scope | on |
| `--fix_d4` | D4 | the original system prompts | on (neutral set) |
| `--fix_d2` | D2 | no filler arms | on: the `none_filler` configs are allowed |
| `--rlm_cue` | D5 | `legacy` | `none`; the pilot also runs `legacy` and `neutral` (RLM scripts only) |
| `--fix_d7` | D7 | `text_agent` as it was | on |
| `--fix_d10` | D10 | `llm_query` returns the child's text | on |
| `--fix_d11` | D11 | unseeded random arm | on |
| `--report_d9` | D9 | no report | on (adds output only) |

Penalty 1.0 is a separate sensitivity setting (`--repetition_penalty 1.0`), not a switch.

Implemented so far, and therefore what `--protocol v2` means today: **D3, D1 (both switches), D4, D2, D11, the D9 report, D5, D7 and D10**; with this, every decision of the table in section 1 is implemented. The other rows are
still decisions only. Every run prints the list of switches that are on, first thing (`protocol switches on: ...`), and
saves it as `protocol_switches_on` in each cell's summary. Resuming a partial run with a different list is refused.

## 2. Decisions

**D3. Relay format.** The sender's turn is relayed together with its stop token. Later prompts are encoded without a
second BOS. Mistral has a BOS only at position 0.
- If a sender turn ended without a stop token because it hit the token cap, the stop token is appended anyway with one
  extra forward pass, in every arm identically. That pass also carries the sender's last sampled token, which the old
  convention never fed back, so no generated token is lost. The stop token appended is the tokenizer's own
  `eos_token_id`. The number of capped hops is logged per cell.
- **Decided 2026-11-27:** for a capped hop the pass feeds `[last, stop]` in one forward pass, so the cache equals the text
  stream "... last <stop>". A natural stop feeds `[stop]`; an empty generation feeds `[stop]`.
- The prompt keeps its BOS when no cache precedes it (the none arm). When any cache precedes it, real, wrong, zeroed,
  random or padded, the BOS is dropped.
- The stream convention changes: a relayed turn is its prompt plus all its generated tokens, stop token included. A1
  and every donor pool must use the same convention (section 4). Pools built before the switch are not valid after it.

**D1. Repetition penalty.** `repetition_penalty` stays 1.05. It is applied to the generated tokens of the current turn
only, in every hop of every arm: the none arm, hop 0 and the text relay included. The first generated token is handled
the same way in all arms. The legacy scope stays available behind a flag. Penalty 1.0 is added as a sensitivity
setting.
- Hop 0 and the receiver hops (1 and 2) have separate switches (`--fix_d1_hop0`, `--fix_d1_receivers`), so the parity fix
  and the hop-0 change can be separated.
- The RLM root's session-wide penalty is unchanged.
- **How it is implemented.** The cache arms already decode as the doc asks: one forward pass over the receiver prompt,
  the first token picked with no penalty, then `generate()` on the generated tokens only. The hops that did not were
  the ones with no cache to continue: hop 0 (always) and every receiver of the none arm, which went through
  `generate()` on the whole prompt, so the penalty also covered the prompt and the first token was penalised. With the
  switch on, such a hop is primed with one forward pass over an empty cache and decodes exactly like a cache hop.
  `--fix_d1_hop0` does this for hop 0, `--fix_d1_receivers` for hops 1 and 2; a cache arm is not touched by either.
- Hop 0 changes its first token (the legacy first token was penalised by the prompt), so `--fix_d1_hop0` can change
  every arm's numbers, not only the none arm's. That is why it has its own switch.

**D4. Prompts.** One neutral system prompt per hop, shared by all arms, true for every arm.
- The v2 primary is `PROMPT_SETS["hotpotqa_neutral"]` from branch `feat/mask-relay`, commit `62baedf`. It is copied in
  with `git show`, not merged. The original prompts are the sensitivity run. Arms are compared only within one prompt
  set.
- **Implemented as** `PROMPT_SETS["hotpotqa_neutral"]` (copied from the commit; a test compares the copy with
  `git show`) and `PROMPT_SETS["2wikimultihopqa_neutral"]` (the same set, as 2Wiki already shares HotpotQA's). With
  `--fix_d4` the chain pipelines, the layer ablations and the `text_agent` relay all take the neutral set, so the text
  and cache arms share one prompt set. `single_agent` has its own one-shot prompt and keeps it. The switch is refused
  for a dataset with no neutral set (GSM8K) and with `--arch two_agent`.

**D2. A none arm with the same positions.** Add the arm `none_filler`: same-length neutral filler tokens in place of the
cache. Keep the plain `none` arm.
- The real arm runs first. The filler length at each hop is the real arm's cache length for that question and hop.
- Two fillers are tested.
- **Implemented as** configs `<real arm>_audit_filler_a` and `_audit_filler_b` (base `A` only, for example
  `A_nopass_audit_filler_a`), allowed only with `--fix_d2`. The fillers (`lakv/filler.py`) are A: a short neutral English
  sentence repeated, B: a single newline token repeated; both start with BOS when the tokenizer has one, so under D3 the
  filler carries the only BOS. With `--fix_d2` every chain cell saves `relay_cache_lens` per question (the cache length
  each receiver was handed); a filler arm reads them from its real arm's cell, so the real arm must come first in
  `--configs` (refused otherwise). A question the real arm has no length for is recorded as skipped in
  `skipped_questions.json`. The filler replaces the cache at every hop independently, as the none arm drops it.

**D5. RLM decision cue.** All RLM arms run with the cue switched off (`--no_kv_decision_cue`). The text arm is flagged
(D6) and reported.
- The pilot runs three variants: no cue, the legacy cue, and a neutral cue that is true in every arm. The proposed neutral
  wording drops the first sentence of the legacy cue and keeps its conditional: "If you now have enough information to
  answer the question, call final_answer(...) instead of checking more passages." It must be fixed before the pilot.
- The timeout rate of every arm is recorded in every variant.
- **Reading an RLM run.** `scripts/compare_runs.py` reads the RLM script's `transcripts.json` as well (layout auto-detected), with the channels
  kv, kv_audit_dropped, kv_audit_length_matched, kv_audit_zeroed, kv_audit_random, kv_audit_mismatched and text standing for the arms
  real, none, wrong, zeroed, random, mismatched and text, and prints the timeouts of both runs.
- **Implemented as** `--rlm_cue legacy|none|neutral` on `scripts/rlm_repl_kv_check.py` (which also takes `--protocol`, so v2 means cue `none` and D10 there) and in `ProtocolSwitches.rlm_cue`
  (default `legacy`, the old behaviour; `--protocol v2` means `none`). `RLMKVSession(cue_variant=...)` appends, after a
  kv splice and the turn marker, the legacy cue, nothing, or `NEUTRAL_DECISION_CUE`, in every kv arm (also none, zeroed,
  random); the text channel never gets a cue and is flagged as D6 in the saved file. With `--rlm_cue none` or `neutral`,
  `--no_kv_decision_cue` is redundant (and refused with `neutral`). A run that names any protocol option saves
  `timeout_rate` and `n_timeouts` for every channel and the cue variant in `transcripts.json`.

**D7. Text relay.** `text_agent` gets the same penalty scope and the same token budget (512) as the kv arms.
- **Implemented as** `--fix_d7`, on `text_agent` and `text_agent_matched` (`lakv_v2/pipeline/text_agent.py`):
  - **Penalty and budget:** the A preset's repetition penalty and final budget (so the penalty a rerun sets on `A` reaches
    the text arm too). Without the switch the config is unchanged (no penalty passed, budget 1536).
  - **Scope (D1):** every receiver is primed with one forward pass over its prompt and decodes with the penalty over its own
    generated tokens only, as a kv-arm hop with a cache does (so the text receivers match the cache arms whatever
    `--fix_d1_receivers` says); hop 0 does the same with `--fix_d1_hop0`. Greedy decoding only; sampling is refused.
  - **Capped-hop rule (D3):** with `--fix_d3` as well, every sender's text is relayed followed by the tokenizer's stop token
    written as text (`<|im_end|>`, `</s>`), which tokenizes back to the stop id, so the receiver's prompt holds the same stop
    token after the sender's turn as the kv arms' relayed cache does, whether the turn stopped by itself or hit the cap.
    The wrong-text (mismatched) donor gets the same stop. Capped turns are counted like the chain's (`d3` per sample,
    `d3_capped_hops` in the summary). Payload bytes still count the decoded text only.

**D8. Padded arm.** It is kept only as a separate, labelled legacy ablation.

**D9. Length-matched arm.** The tolerance stays at +/-5%. The skipped questions are reported per cell. The analysis
uses the matched subset, and real vs none is reported on the full set as well.
- **Implemented as** `--report_d9`, output only: `d9_report.json` in the run directory (and a printout at the end of the
  run) with, per `<base>_audit_length_matched` cell, the skipped questions and reasons, the matched question indices,
  how many donor/real length ratios fall outside the tolerance, and real vs none (`<base>` against
  `<base>_audit_dropped`) on the full set and on the matched subset: accuracy, discordant counts, exact McNemar p.
  Nothing it reads or writes changes a result.

**D10. Sandbox.** `llm_query` returns a placeholder in the kv channels.
- **Implemented as** `--fix_d10` (`RLMKVSession(fix_d10=True)`): in a kv channel `llm_query` returns the fixed string
  `KV_CHANNEL_PLACEHOLDER` ("[the sub-call's answer was added to your context]") in every arm, so the root's code cannot hand
  the child's text to `final_answer` (a route that gave the zeroed and random arms the real answer). `child_texts` still keeps
  the decoded text for inspection. The text channel is unchanged.

**D11. Random arm.** It is seeded.
- **Implemented as** a generator seeded from (audit seed, question, hop) (`crc32`, as the corruption modes do), used when
  `--fix_d11` is on and no generator is passed: the same question gets the same noise on every run, a different question,
  hop or `--audit_donor_seed` a different one. Each tensor still gets noise with its own mean and standard deviation.

**D12. Mistral fan-in keeps each child's BOS in the merged cache (decided 2026-12-01; not fixed, reported).** Each child of
the fan-in is a complete sequence of its own, so each cache starts with the child's BOS. The merged cache therefore holds one
BOS per child (two for two children), at positions 0 and at the start of child 1, while D3's rule for the chain is a BOS at
position 0 only. D3 does apply at the aggregator: its prompt has no BOS of its own after a cache.
- Applies to the **cache arms** of the fan-in on models with a BOS (Mistral). Qwen has no BOS, so nothing differs there.
- The **text arm** differs: no cache is merged, the children's texts are written into the aggregator's prompt, and that prompt
  keeps its single BOS. So on Mistral the cache arms and the text arm differ in BOS count, on top of D6-style differences.
- Not removed because stripping a later child's BOS would change what that child computed (its first token would no longer
  attend to a BOS), and nobody has measured the effect. Every Mistral fan-in result must be reported with this note.
- Not verified on a real Mistral model.

## 3. Implementation order, and the gates of every step

Order: D3, D1, D4, then D2 + D11 + D9 reporting, then D5, D7 and D10 (D7 is the chain's text baseline, not RLM; it comes
after D1 because it reuses its scope code). A step is finished only when all three gates in its row pass. Every step
also keeps a v1 regression gate: with every switch off, the pipeline's output on fixed tiny-model inputs is identical to
the golden file captured before the first switch was added (`tests/golden/pipeline_v1.json`).

| Step | Decision | xfail tests that must flip to passing | A1 re-run that must still pass | n=100 pilot, old vs new, one cell |
|---|---|---|---|---|
| 1 | D3 (`--fix_d3`) | `test_every_relayed_sender_turn_ends_with_a_stop_token` (qwen, mistral); `test_no_bos_token_sits_in_the_middle_of_a_mistral_receiver_input` | the A1 v2 variant (section 4) on Qwen2.5-3B fp32, Qwen3-1.7B fp32 and Mistral bf16 | Mistral 2Wiki: arms real, none, wrong; v1 reference = the saved cell; log the capped hops |
| 2 | D1 (`--fix_d1_receivers`, then `--fix_d1_hop0`) | `test_repetition_penalty_covers_the_same_tokens_in_every_arm` (qwen, mistral); `test_first_generated_token_is_picked_under_the_same_processors_in_every_arm` (qwen, mistral) | the same three, and also at `--repetition_penalty 1.05`: the first A1 run in which the penalty scope is equal in the cache and text arms | Qwen2.5 HotpotQA: real, none, wrong at 1.05 with receivers only, then with hop 0 too, plus the 1.0 sensitivity setting |
| 3 | D4 (`--fix_d4`) | `test_every_sentence_in_the_receiver_prompt_is_true_for_every_arm` (qwen, mistral) | the same three (prompts change the streams) | Qwen2.5 HotpotQA: real, none, wrong with the neutral prompts; the original prompts are the sensitivity run |
| 4 | D2 (`--fix_d2`) | none flips; `test_receiver_tokens_start_at_the_same_position_in_every_arm` is retargeted to real vs `none_filler` and must then pass | the same three, plus a filler check: filler cache equals the same filler as text | Qwen2.5 HotpotQA: real first, then none, none_filler with filler A and filler B |
| 5 | D11 (`--fix_d11`) | `test_random_arm_noise_is_reproducible` | Qwen2.5-3B fp32 only, as a regression check | none (it changes only the random arm's noise draw) |
| 6 | D9 reporting (`--report_d9`) | none flips; the two D9 tests become label checks (skipped questions listed; ratio within 5%) | none needed (reporting only) | none (no number changes) |
| 7 | D7 (`--fix_d7`) | `test_text_relay_sets_the_same_repetition_penalty_as_the_kv_arms`; `test_text_relay_final_token_budget_equals_the_kv_arms` | the same three (shared scope code with step 2) | Qwen2.5 HotpotQA: text_agent, old vs new |
| 8 | D5 (`--rlm_cue`) | none flips; `test_rlm_decision_cue_is_true_in_every_kv_arm` is retargeted to "no cue token in any kv arm" and must then pass | Qwen2.5-3B fp32 only, as a regression check | Qwen2.5 HotpotQA, n=50 (no n=100 RLM reference exists): the RLM ladder with no cue, the legacy cue and the neutral cue; timeout rate of every arm |
| 9 | D10 (`--fix_d10`) | `test_child_text_cannot_reach_the_final_answer_in_a_zeroed_kv_arm` | Qwen2.5-3B fp32 only, as a regression check | the same n=50 RLM ladder, cumulative with step 8 |

Not covered by a step because the decision keeps the difference: D6 (the RLM text arm differs by design; flagged and
reported), D8 (legacy ablation), and the +/-5% of D9. Their tests stay expected failures or become label checks
(section 5).

Pilots are cumulative: the pilot of step k runs v1 plus steps 1 to k. Pilot cells are Qwen2.5 HotpotQA and Mistral
2Wiki. An n=100 pilot of three arms costs about a third of the arms' time in plan (a) of `logs/GPU_RUN_PLAN.md`, plus
a donor pool when the wrong arm is included.

## 4. A1 under v2

- The A1 scripts and their frozen rule are not touched. A1 compares a relayed cache with the same tokens given as text.
  Its stream convention is the v1 one: the sender's last sampled token is not in the cache. After D3 the stream contains
  the stop token, so A1 needs a v2-aware variant, `scripts/a1_cache_equals_text_v2.py`, which imports the frozen
  thresholds from the original script instead of copying them.
- Models: Qwen2.5-3B fp32, Qwen3-1.7B fp32 (n=50 each; both passed the frozen rule on the v1 convention with answer
  agreement 1.0) and Mistral-7B bf16 (it does not fit in fp32 on a 24 GB card).
- **Pass criteria of the A1 v2 variant, and of the Mistral bf16 A1 run.** Declared here, before any such run, at the
  frozen thresholds of `scripts/a1_cache_equals_text.py`:
  1. zero position or mask continuity problems;
  2. zero cache-length mismatches;
  3. mean KL of every question's receiver hops at most `MAX_MEAN_KL_NATS` (0.05 nats);
  4. decisive top-1 agreement at least `MIN_TOP1_AGREEMENT_DECISIVE` (0.99) on every question, with a decisive position
     defined by `DECISIVE_MARGIN_LOGITS` (1 logit).
- **Answer agreement is reported, not gated.** It is reported (raw and parsed answers, count and fraction) next to the
  sdpa-versus-eager text-versus-text noise floor measured on the same questions (`scripts/a1_noise_floor.py`,
  `docs/A1_FOLLOWUP_RULES.md` rule 3). The reason is the 7B bf16 Qwen2.5 run, which failed the frozen answer-agreement
  threshold at 0.92 with zero continuity or length problems and decisive top-1 agreement of 0.9996
  (`logs/A1_FOLLOWUP.md`).
- **The noise floor for the A1 v2 variant** is measured with `scripts/a1_noise_floor.py --fix_d3`, which uses the same D3
  stream and the same text chain as `scripts/a1_cache_equals_text_v2.py`; its summary then carries `"stream": "d3"`, and the
  v2 script refuses a noise-floor directory without it (or one made for another model). Rule 3 of the old noise floor is
  only evaluated against a gate of the same model, and never with `--fix_d3` (the saved gate is on the old stream);
  otherwise it is skipped and the output says so.

## 4b. Fan-in (B5), added 2026-12-01

The fan-in (`lakv/recursive_pipeline.py`) runs with D3, D1, D4, D7 and D11 on. Decisions that the earlier sections do not
cover: the aggregator prompt is `NEUTRAL_AGGREGATOR_PROMPTS` (true in every arm, `b1` = the chain's `v2_neutral_b` wording);
each child's cache ends with its stop token; the aggregator prompt has no second BOS after a cache; a child's own BOS
stays, because each child is a complete sequence on its own (**not verified** for Mistral: the merged cache has a BOS at
the start of each child). Arms and their settings: `harness/fanin_arms.py`.

## 4c. Delegation, added 2026-12-01

**Decision (2026-12-01): the delegation root prompt gets one neutral sentence, true in every arm.** The RLM+KV session runs
with D5 (`none`), D10 and D11 on. The v1 root prompt tells the root that anything it prints is shown back to it and to "reason
about what comes back". That is not true in the kv channels (the turn's stdout is dropped and, in the none, zeroed and random
arms, nothing useful comes back). `prompt_wording` (from the cell's template) appends, after the whole v1 prompt:

- wording `neutral` and `b1` (template `v2_neutral_b`): "After a sub-call, its answer may or may not reach you: it may be
  printed back to you, it may be added to your context, or it may not appear at all."
- wording `b1_explicit` (template `v2_neutral_c`): the same sentence, then "Whatever reaches you from a sub-call may or may not be
  about the question above."

Both are modal sentences, checked by `harness/prompt_truth.py` (no false or misleading sentence in any arm). Compare arms only
within one wording; the text arm gets the same sentence (it is true there too). Budgets: `max_new_tokens` for every root turn and sub-call.
The trace and the `hit_limit` flags are described in `RUNBOOK.md`.

## 7. Qwen3 thinking mode, added 2026-12-01

One rule, for the chain, the text relay and the fan-in:

- The relayed cache (and the relayed text) holds the `<think>` block **exactly as the sender generated it**. It is what the
  sender computed, so nothing is cut out of what the receiver gets.
- Scoring reads **only the text after the last `</think>`** of the final agent's output.
- If the final output has **no `</think>`**, the answer was never reached. The question is scored wrong and its final agent
  is counted as having hit its limit (`hit_limit_agent2` is true, `think_unclosed` is true in the log), so the matrix
  summary's "limit hits excluded" accuracy leaves it out.
- `thinking: true` turns on `enable_thinking=True` in every chat template (chain, text relay, fan-in). The cell's
  `max_new_tokens` (2048) is the budget of every agent. Thinking logs and donor pools have `_think` in their folder name, so
  they never mix with non-thinking ones. Only Qwen3 models accept the flag.
- `</think>` is a normal (non-special) token in the Qwen3 tokenizer, so `skip_special_tokens=True` keeps it
  (`tests/test_thinking.py` checks this on the real tokenizer when it is cached).

## 5. The strict xfails and the decisions that cover them

Generated by `python scripts/xfail_map.py`; a test keeps this table in sync with `tests/test_arm_parity.py`.
Outcome: `flips` = passes once the fix is in and the test builds its pipelines with the fix on; `retarget` = the
decision does not make it pass as written, the test must be rewritten against the new arm; `permanent` = the decision
keeps the difference on purpose.

| Test | Runs | Decision | Fix that should flip it | Outcome | Note |
|---|---|---|---|---|---|
| `test_rlm_text_and_kv_arms_append_the_same_kind_of_tokens` | 1 | D6 | None. The text arm is flagged (D6) and reported | permanent | The channels differ by design (text versus cache). |
| `test_padded_arm_donor_needs_no_cutting_or_padding` | 2 | D8 | None. The padded arm is kept only as a labelled legacy ablation | permanent | Convert to a check that the arm is labelled legacy. |

Total 3 strict xfail runs: 0 flip with the decisions as written, 0 need the test retargeted, 3 stay expected failures by design.

Count of xfails that no decision covers: none.

Implemented so far: **D3** (`--fix_d3`), **D1** (`--fix_d1_hop0`, `--fix_d1_receivers`), **D4** (`--fix_d4`) and **D2**
(`--fix_d2`). Their strict xfail runs now pass and were removed from the table above: D3 three runs (21 to 18), D1 four
(`test_repetition_penalty_covers_the_same_tokens_in_every_arm` and `test_first_generated_token_is_picked_under_the_same_processors_in_every_arm`,
each for Qwen and Mistral), D4 two (`test_every_sentence_in_the_receiver_prompt_is_true_for_every_arm`, Qwen and Mistral),
D11 one (`test_random_arm_noise_is_reproducible`), D9 two (turned from expected failures into label checks: the saved wrong arm stays within the tolerance, and the report lists every skipped question), D10 one (`test_child_text_cannot_reach_the_final_answer_in_a_zeroed_kv_arm`, the session is built with `fix_d10=True`), D7 two (`test_text_relay_sets_the_same_repetition_penalty_as_the_kv_arms` and `test_text_relay_final_token_budget_equals_the_kv_arms`, now building the text relay through the evaluator with the switch), D5 one (`test_rlm_decision_cue_is_true_in_every_kv_arm`, retargeted as the table said to `test_no_cue_token_is_appended_in_any_kv_arm_when_the_cue_is_off`), D2 two (`test_receiver_tokens_start_at_the_same_position_in_every_arm`, retargeted to real vs `none_filler` as the table
had said, now `test_receiver_tokens_start_at_the_same_position_in_real_and_filler_arms`); 18 to 3 runs after D1, D4, D2, D11, D9, D5, D7 and
D10: only the three that stay expected failures by design (D6, D8). With the switches off the same checks still fail, which `tests/test_d3_switch.py`, `tests/test_d1_switch.py`,
`tests/test_d4_switch.py`, `tests/test_d2_switch.py`, `tests/test_d11_switch.py`, `tests/test_d7_switch.py` and `tests/test_d10_switch.py` assert (D9 has `tests/test_d9_report.py`, D5 `tests/test_d5_switch.py`).

## 6. Points still open

1. D3 does not make Qwen's relayed stream a canonical chat: a system message still appears in the middle of the
   conversation. It repairs the missing stop token and, for Mistral, the BOS, which is the whole of Mistral's template.
2. D7. Equal penalty and budget do not equalise the text relay's message structure; that is D6's kind of difference. The
   capped-hop rule of D3 must also be applied to the text relay's relayed turns.
3. The A1 v2 gate no longer gates answer agreement on fp32 models either, where it was 1.0. It is reported there too; a
   value below 1.0 on an fp32 model should be treated as a warning even though it is not a failure.
4. The neutral prompts shift every arm's numbers (the Finalizer loses "copied from the context"; the Verifier's task is
   weaker). Compare only within a prompt set.
5. D1 reaches the text relay through `--fix_d7` only; the RLM root keeps its session-wide penalty (D1).
6. D1 moves hop 0 from `model.generate()` on the whole prompt to prime-then-decode. The two paths agree on the tiny
   test models (same hidden states, same cache); on a real model the numerics of the prefill may differ in the last
   digits, so a v1 hop 0 and a D1 hop 0 are not guaranteed to produce the same tokens even when the penalty does not
   change the argmax. Not measured on real weights.
7. `skipped_questions.json` is written next to `experiment_results.json` (new file; the existing files are unchanged
   except for the `protocol_switches_on` key in each cell summary).
8. The A1 v2 text arm (`model.generate()` on the whole text) still penalises the whole text, while the cache arm
   penalises generated tokens only. It matters only when D1 is on with a penalty other than 1.0, and it is left open.
   If v2 uses penalty 1.0 in every arm, D1 and the text-arm scope issue become moot; decide after the penalty-1.0
   rerun reports its capped-hop count.
9. `single_agent` keeps its own prompt under `--fix_d4`, so a `single_agent` number must not be compared with a v2 cell
   without saying so.
10. **Known property, not a fix: the text relay re-tokenizes decoded text.** A cache arm relays the token ids the sender generated;
    the text arm decodes them and the receiver's tokenizer encodes the text again, inside a user message. `scripts/check_d7_tokens.py`
    (real Qwen2.5 and Mistral tokenizers, no weights; 3 questions, a turn that stopped by itself and a capped one) shows:
    - **Qwen2.5:** the sender turn and its stop token are the same ids in both arms.
    - **Mistral-7B-Instruct-v0.3:** the same ids except the first id of the turn. Sentencepiece writes the first word of a text
      standalone as `<space>word` (`▁The`, 1183) but as `word` (`The`) right after the newline that precedes it in the text arm's
      message, so the text arm's first id differs; every other id and the `</s>` stop id (2) are equal. More generally a real
      generation is not guaranteed to survive decode-then-encode unchanged, for either model.
    We keep it. It is the realistic text baseline: a text relay *is* decoded text that the next model tokenizes afresh. We do not
    insert a leading space or otherwise force token identity, because that would make the text arm a token relay.
    **What it means for the content-matched control (B1, `logs/B1_DESIGN.md`):** "same content in both channels" can be exact at the
    level of text and of the donor's token ids, but not of the receiver's tokens for Mistral: the text arm's turn differs from the
    cache arm's by about one token per relayed turn (the first id) plus any decode-encode drift. B1 therefore matches length in
    tokens as each channel sees them, reports the measured per-turn difference, and states the content match as "same text,
    same donor ids, equal up to the re-tokenization of each turn's first token".
11. **Open, wording to approve: the neutral receiver prompt must be true in every arm.** `hotpotqa_neutral` (D4) says the Verifier's
    context "may or may not include earlier work **on this question** by another agent". Read strictly it is true in every arm (a
    possibility). But in a wrong-donor arm (wrong cache, wrong text) the context does hold earlier work, about *another* question, and the
    sentence suggests it is about this one; so it is true yet misleading there. `harness/prompt_truth.py` and `tests/test_prompt_truth.py`
    check both over the arms real, none, dropped, wrong, zeroed, random, filler a and b, text real and text wrong (and the prompts the
    pipelines of those arms actually hold): the original `hotpotqa` prompts assert things that are false in all but the real arms; the
    approved `hotpotqa_neutral` has no false sentence but is misleading in the two wrong arms; the proposals below have neither defect.
    **Proposed new sets, not the default** (`--fix_d4 --d4_wording b1|b1_explicit`; the default stays `neutral`, kept as the sensitivity run):
    - `hotpotqa_neutral_b1` (recommended): Verifier "You are a verification agent working on the question below. Your context may or may not
      include earlier work by another agent. If it does, check that work against whatever evidence you have and correct it if it is not
      supported. Then state your answer to the question explicitly." The Finalizer is unchanged from `hotpotqa_neutral`. The only edit is
      the removal of "on this question".
    - `hotpotqa_neutral_b1_explicit` (sensitivity): says the topic openly as a possibility ("any earlier work in it may or may not be about
      the question below. If it does include earlier work about the question below, check ..."; the same for the Finalizer). True and not misleading
      in every arm, but it is itself a hint to distrust the context; compare arms only within one wording.
    Awaiting approval of the wording before either becomes the default of D4 or of B1.

**B1 switch (`--b1`, not part of the v2 bundle):** turns on the text-stream arms and the shared donor record of `logs/B1_DESIGN.md` (section 10). It needs `--fix_d3` and changes nothing for the other arms.

## 8. Decisions added 2026-12-01 (analysis branch)

1. **Tuning is per model, on the HotpotQA dev split.** Each model gets its own frozen settings from HotpotQA dev.
2. **2Wiki, QuALITY and GSM8K reuse those settings.** They are not tuned again on their own dev splits.
3. **Long-context (QuALITY) statistics carry a clustering caveat.** The test split has 300 questions on 17 articles.
   Questions on one article share their context, so they are not independent. The exact McNemar p-values of longctx
   cells assume independent questions and must be read with this caveat: with fewer than 20 clusters they are too
   small. Every longctx cell is therefore also reported with a cluster bootstrap 95% CI (articles are resampled, not
   questions), next to the plain CI: `cluster_bootstrap_accuracy_ci` and `cluster_bootstrap_diff_ci` in `harness/stats.py`,
   shown by `search/plot_results.py matrix` and `scripts/make_tables.py`. No cluster-adjusted p-value is computed.

### 8.1 Decision (2026-12-01): the delegation root prompt is true in every arm

The v1 root prompt (`lakv/rlm_repl.py`, `RLM_SYSTEM_PROMPT`) says that output always comes back. In the kv channels a turn that
calls `llm_query` gets only a turn marker back, and in the none, zeroed and random arms nothing useful comes back, so three sentences
were false in some arm (found by `scripts/export_prompts.py`). For `v2_neutral_b` and `v2_neutral_c` they are now replaced, and the
wording's own neutral sentence is still appended. The v1 prompt (wording None) is unchanged byte for byte.
Code: `NEUTRAL_REWRITES` and `neutral_root_prompt()` in `lakv/rlm_repl_kv.py`.

| | Old (v1, and v2 until now) | New |
|---|---|---|
| 1 | Anything you print() -- or the value of the last line, even without print() -- will be shown back to you (truncated if long). You may take multiple turns: inspect passages, call llm_query with the actual text of the ones that look relevant, reason about what comes back, and call final_answer(...) once you know the answer. | Anything you print() -- or the value of the last line, even without print() -- may or may not be shown back to you. You may take multiple turns: inspect passages, call llm_query with the actual text of the ones that look relevant, use whatever of their answers reaches you, and call final_answer(...) once you know the answer. |
| 2 | The system runs your code and reports back what happened AS A SEPARATE MESSAGE, AFTER you write it -- never write your own guess at what that report will say. Only write the code; wait for the real result: | The system runs your code. A report of what happened may or may not follow as a separate message, after you write it -- never write your own guess at what a report will say. Only write the code: |
| 3 | The system then reports back to you (you do not write this part yourself): | In this example the system reported back (you do not write this part yourself): |

Consequence: delegation cells run under v2 use the new prompt, so their root prompt digest changes (`root_prompt_digest` in the pool
fingerprint). No delegation result under the old prompt may be mixed with them. Tests: `tests/test_delegation_v2.py`
(`test_no_delegation_prompt_asserts_that_output_is_returned`) and `tests/test_export_prompts.py`.
