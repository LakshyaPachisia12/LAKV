# Protocol v2

Decisions of 2026-11-26, taken after `logs/ARM_PARITY.md` and written down before any of them is implemented. They
apply the rule in `docs/ARM_PARITY_RULE.md`: arms may differ only in the cache content at the relay point. Decision
labels D1 to D11 are the difference labels of `logs/ARM_PARITY.md`. This file records decisions, not results.

The repetition-penalty rerun and the end-of-turn token test (`logs/GPU_RUN_PLAN.md`) are independent of this protocol
and run on the v1 code.

## 1. The flag

Everything below sits behind `--protocol v2`. The default is `--protocol v1`, so every old run stays reproducible.
Under v1 nothing changes, byte for byte.

## 2. Decisions

**D3. Relay format.** The sender's turn is relayed together with its stop token. Later prompts are encoded without a
second BOS. Mistral has a BOS only at position 0.

**D1. Repetition penalty.** `repetition_penalty` stays 1.05. It is applied to the generated tokens of the current turn
only, in every hop of every arm: the none arm, hop 0 and the text relay included. The first generated token is handled
the same way in all arms. The legacy scope stays available behind a flag. Penalty 1.0 is added as a sensitivity
setting.

**D4. Prompts.** One neutral system prompt per hop, shared by all arms, true for every arm.

**D2. A none arm with the same positions.** Add the arm `none_filler`: same-length neutral filler tokens in place of the
cache. Keep the plain `none` arm.

**D5. RLM decision cue.** All RLM arms run with `--no_kv_decision_cue`. The text arm is flagged (D6) and reported.

**D7. Text relay.** `text_agent` gets the same penalty scope and the same token budget (512) as the kv arms.

**D8. Padded arm.** It is kept only as a separate, labelled legacy ablation.

**D9. Length-matched arm.** The tolerance stays at +/-5%. The skipped questions are reported per cell. The analysis
uses the matched subset, and real vs none is reported on the full set as well.

**D10. Sandbox.** `llm_query` returns a placeholder in the kv channels.

**D11. Random arm.** It is seeded.

## 3. Implementation order, and the gates of every step

Order: D3, D1, D4, then D2 + D11 + D9 reporting, then the RLM items (D5, D7, D10). A step is finished only when all
three gates in its row pass. Every step also keeps a v1 regression gate: with `--protocol v1` the pipeline's output on
a fixed tiny-model question is token-for-token identical to a golden file captured before the step.

| Step | Decision | xfail tests that must flip to passing | A1 re-run that must still pass | n=100 pilot, old vs new, one cell |
|---|---|---|---|---|
| 1 | D3 | `test_every_relayed_sender_turn_ends_with_a_stop_token` (qwen, mistral); `test_no_bos_token_sits_in_the_middle_of_a_mistral_receiver_input` | Qwen2.5-3B fp32, Qwen3-1.7B fp32, Mistral bf16, all with the v2 stream convention (section 4) | Mistral 2Wiki: arms real, none, wrong; v1 reference = the saved cell |
| 2 | D1 | `test_repetition_penalty_covers_the_same_tokens_in_every_arm` (qwen, mistral); `test_first_generated_token_is_picked_under_the_same_processors_in_every_arm` (qwen, mistral) | the same three, and now also at `--repetition_penalty 1.05`: the first A1 run in which the penalty scope is equal in the cache and text arms | Qwen2.5 HotpotQA: real, none, wrong, at 1.05 (v2 scope), plus the 1.0 sensitivity setting |
| 3 | D4 | `test_every_sentence_in_the_receiver_prompt_is_true_for_every_arm` (qwen, mistral) | the same three (prompts change the streams) | Qwen2.5 HotpotQA: real, none, wrong; steps 1 and 2 on |
| 4 | D2 | none flips; `test_receiver_tokens_start_at_the_same_position_in_every_arm` is retargeted to real vs `none_filler` and must then pass | the same three, plus a filler check: filler cache equals the same filler as text | Qwen2.5 HotpotQA: arms real, none, none_filler |
| 5 | D11 | `test_random_arm_noise_is_reproducible` | Qwen2.5-3B fp32 only, as a regression check | none (it changes only the random arm's noise draw) |
| 6 | D9 reporting | none flips; the two D9 tests become label checks (skipped questions listed; ratio within 5%) | none needed (reporting only) | none (no number changes) |
| 7 | D7 | `test_text_relay_sets_the_same_repetition_penalty_as_the_kv_arms`; `test_text_relay_final_token_budget_equals_the_kv_arms` | the same three (shared scope code with step 2) | Qwen2.5 HotpotQA: text_agent, old vs new |
| 8 | D5 | none flips; `test_rlm_decision_cue_is_true_in_every_kv_arm` is retargeted to "no cue token in any kv arm" and must then pass | Qwen2.5-3B fp32 only, as a regression check | Qwen2.5 HotpotQA, n=50 (no n=100 RLM reference exists): RLM ladder with and without the cue; record the timeout rate of every arm |
| 9 | D10 | `test_child_text_cannot_reach_the_final_answer_in_a_zeroed_kv_arm` | Qwen2.5-3B fp32 only, as a regression check | the same n=50 RLM ladder, cumulative with step 8 |

Not covered by a step because the decision keeps the difference: D6 (the RLM text arm differs by design; flagged and
reported), D8 (legacy ablation), and the +/-5% of D9. Their tests stay expected failures or become label checks
(section 5).

Pilots are cumulative: the pilot of step k runs v1 plus steps 1 to k. Pilot cells are Qwen2.5 HotpotQA and Mistral
2Wiki. An n=100 pilot of three arms costs about a third of the arms' time in plan (a) of `logs/GPU_RUN_PLAN.md`, plus
a donor pool when the wrong arm is included.

## 4. A1 under v2

- The A1 scripts and their frozen rule are not touched. A1 compares a relayed cache with the same tokens given as text.
  Its stream convention is the v1 one: the sender's last sampled token is not in the cache. After D3 the stream contains
  the stop token, so A1 needs a v2-aware variant (a new script that imports the frozen thresholds instead of copying
  them). Run on the old script, a correct v2 would fail A1 for the wrong reason.
- Models and baselines. Qwen2.5-3B fp32 and Qwen3-1.7B fp32 (n=50) passed the frozen rule on the v1 convention (answer
  agreement 1.0 in both). They are the "must still pass" gates. Mistral-7B does not fit in fp32 on a 24 GB card, so it
  runs in bf16.
- The frozen answer-agreement threshold cannot gate bf16 models. The 7B bf16 Qwen2.5 run failed it at 0.92 with zero
  continuity or length problems and decisive top-1 agreement of 0.9996 (`logs/A1_FOLLOWUP.md`). For Mistral bf16 the
  proposed gate, to be declared before its first run, is: the frozen continuity, length, KL and decisive-top-1 criteria,
  with answer agreement reported against the sdpa-versus-eager text-versus-text noise floor
  (`docs/A1_FOLLOWUP_RULES.md`, rule 3) and not gated.

## 5. The 21 strict xfails and the decisions that cover them

Generated by `python scripts/xfail_map.py`; a test keeps this table in sync with `tests/test_arm_parity.py`.
Outcome: `flips` = passes once the fix is in and the test builds its pipelines under `--protocol v2`; `retarget` = the
decision does not make it pass as written, the test must be rewritten against the new arm; `permanent` = the decision
keeps the difference on purpose.

| Test | Runs | Decision | Fix that should flip it | Outcome | Note |
|---|---|---|---|---|---|
| `test_first_generated_token_is_picked_under_the_same_processors_in_every_arm` | 2 | D1 | Same scope for the first token in every arm | flips | The test counts the pipeline's own first-token picks, a mechanism. It flips only if the none arm takes the same prime-then-handoff path; otherwise rewrite it to compare the ids visible to the penalty at the first token. |
| `test_repetition_penalty_covers_the_same_tokens_in_every_arm` | 2 | D1 | Penalty applies to the current turn's generated tokens only, in every hop of every arm | flips |  |
| `test_receiver_tokens_start_at_the_same_position_in_every_arm` | 2 | D2 | Add the none_filler arm (same-length neutral filler in place of the cache) | retarget | It compares real with the plain none arm, which is kept and still starts at position 0. Compare real with none_filler instead. |
| `test_every_relayed_sender_turn_ends_with_a_stop_token` | 2 | D3 | Relay the sender's turn together with its stop token | flips |  |
| `test_no_bos_token_sits_in_the_middle_of_a_mistral_receiver_input` | 1 | D3 | Encode later prompts without a second BOS (Mistral: BOS only at position 0) | flips |  |
| `test_every_sentence_in_the_receiver_prompt_is_true_for_every_arm` | 2 | D4 | One neutral system prompt per hop, shared by all arms | flips | The fixture must read the system prompts from the v2 pipeline config. |
| `test_rlm_decision_cue_is_true_in_every_kv_arm` | 1 | D5 | Run all RLM arms with --no_kv_decision_cue | retarget | With the cue off there is no sentence left to be false. Rewrite to assert that no cue token is appended in any kv arm. |
| `test_rlm_text_and_kv_arms_append_the_same_kind_of_tokens` | 1 | D6 | None. The text arm is flagged (D6) and reported | permanent | The channels differ by design (text versus cache). |
| `test_text_relay_final_token_budget_equals_the_kv_arms` | 1 | D7 | text_agent gets the same 512-token budget | flips |  |
| `test_text_relay_sets_the_same_repetition_penalty_as_the_kv_arms` | 1 | D7 | text_agent gets the same penalty scope as the kv arms | flips | The test reads a repetition_penalty field on TextAgentPipelineConfig; give it that field. |
| `test_padded_arm_donor_needs_no_cutting_or_padding` | 2 | D8 | None. The padded arm is kept only as a labelled legacy ablation | permanent | Convert to a check that the arm is labelled legacy. |
| `test_wrong_arm_cache_length_equals_the_real_cache_length` | 1 | D9 | None. The tolerance stays at +/-5% | permanent | Convert to a check that the ratio stays within 5%. |
| `test_wrong_arm_covers_every_question` | 1 | D9 | None. Skipped questions are reported per cell; analysis uses the matched subset | permanent | Convert to a check that the report lists the skipped questions. |
| `test_child_text_cannot_reach_the_final_answer_in_a_zeroed_kv_arm` | 1 | D10 | llm_query returns a placeholder in the kv channels | flips |  |
| `test_random_arm_noise_is_reproducible` | 1 | D11 | Seed the random arm per question | flips | The test calls apply_causal_audit directly with no generator, so the seed must be derived inside it. |

Total 21 strict xfail runs: 13 flip with the decisions as written, 3 need the test retargeted, 5 stay expected failures by design.

Count of xfails that no decision covers: none.

## 6. Points to settle before coding (not decisions)

Raised while writing this document. Each one changes what a step must do.

1. D3 and a capped sender. When a hop stops at the 512-token cap there is no stop token to relay. Decide whether to
   append the template's end-of-turn token anyway or leave the turn open.
2. D3 does not make Qwen's relayed stream a canonical chat: a system message still appears in the middle of the
   conversation. It repairs the missing stop token and, for Mistral, the BOS, which is the whole of Mistral's template.
3. D1 and hop 0. Hop 0 is identical across arms, so including it removes no confound. It changes every result of every
   arm and every earlier number. Consider making it a separate switch so a pilot can separate the parity fix (hops 1 and
   2) from the hop-0 change.
4. D1 and the RLM root. The root's penalty is deliberately session-wide (all turns), because a per-turn scope brought
   repetition loops back. It is identical in all RLM arms already. Keep the session scope there.
5. D2. The filler's length must equal the real cache's length at that hop, which depends on the real arm's own hop-1
   output. Take the length from a real-arm run of the same question, so none_filler needs real first. Its content also
   matters; test two fillers.
6. D5 removes the nudge that made kv sessions finish. Expect more timeouts in every kv arm, real included. A cue that is
   true in every arm (it names no sub-call result) would keep the finishing behaviour and remove the false premise; it
   could be one extra pilot arm.
7. One flag for eleven changes hides which one moved a number. Give each fix its own switch under the `--protocol v2`
   bundle so the pilots can run cumulatively and in isolation.
8. D4. The neutral set on branch `feat/mask-relay` (commit 62baedf) is the natural base, but it drops "copied from the
   context" from the Finalizer and weakens the Verifier's task. Both shift every arm's numbers. Compare only within a
   prompt set.
9. D7. Equal penalty and budget do not equalise the text relay's message structure; that is D6's kind of difference.
