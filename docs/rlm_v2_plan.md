# Delegation v2 plan (branch exp/rlm-v2)

Why: the first delegation cell (`deleg_qwen25_hotpot`, n=300) had no power. 89/300 real-arm sessions hit a limit (79 ran out
of the 10-turn budget), 94/300 never called `llm_query` (so real and none are identical there by construction), and when
`llm_query` was called the sub-agent usually got one passage and answered "not provided".

## What I read (facts)

- `harness/delegation_runner.py`: `MAX_TURNS = 10` is a module constant; `make_session` builds one `RLMKVSession` per plan.
- `harness/delegation_arms.py`: arms `real, none, wrong, zeroed, random`; `real@text` is the text channel of `real`.
- `lakv/rlm_repl_kv.py`, `RLMKVSession.run`: the root gets a system prompt that says it has `question` and `passages` and
  reads the passages itself. `llm_query(text)` runs a fresh sub-agent on exactly `text` (`_run_child`). The root's
  `passages` list is the whole 10-passage context.
- The confirmation gate is the `low_exploration_confirmed` block in `run`: the first `final_answer` made after fewer than 3
  `passages` reads is undone and the root is asked to confirm.
- Two more nudges exist in `run`: the repetition nudge and the grounding nudge ("you called llm_query more than once without
  reading `passages`"). The grounding nudge is false when the root has no passages.
- `configs/matrix.yaml`: `deleg_qwen25_hotpot` has `layout: delegation`, n=300, arms `*core` (incl. `random`).
- The structured loader `load_hotpotqa_structured` has no gold titles. `run.py::_gold_titles(item)` has them for the chain.

## What I will change (all behind the new layout name `delegation_v2`; the old layout must still reproduce)

1. `lakv/rlm_repl_kv.py` (new constructor options, all defaulting to the old behaviour):
   - `confirm_gate=True` (v2 passes False): skips the confirmation block.
   - `child_passages=None` (v2 passes the gold passages): the sub-agent's prompt is those passages plus the root's text.
     The sandbox gets `passages=[]`, so the root sees only the question and the REPL.
   - `require_llm_query=False` (v2 True): if no `llm_query` has been called after the root's turn 3, append one fixed line
     telling it to call `llm_query` (once per session; `nudged_llm_query` is returned). The grounding nudge is switched off
     in v2 because its text would be false.
   - `RLMKVRunResult` gets `nudged_llm_query: bool`.
2. `lakv/rlm_repl_kv.py`: a v2 root prompt (`RLM_V2_SYSTEM_PROMPT`): the root has `question` and `llm_query`, the documents
   are only visible to the sub-agent. Same neutral sentence about the answer maybe not reaching it as the old prompt.
3. `harness/delegation_arms.py`: `KV_ARMS_V2` = real, none, wrong, zeroed (no random). `delegation_arm(..., layout)`.
4. `harness/condition_plan.py`: accept `layout: delegation_v2`, config name `delegation_v2_<relay>_<arm>` (so logs and donor
   pools never collide with the old cell).
5. `harness/delegation_runner.py`: `MAX_TURNS_V2 = 20`; `make_session` builds the v2 session when the plan is v2; the
   wrong-arm donor pool goes to its own folder (`delegation_v2/length_matched`) with `layout`, `max_turns` and the v2 prompt
   digest in its fingerprint; log rows get `nudged_llm_query`. A new loader adds `gold_passages` to each question.
6. `harness/condition_runner.py`: route `delegation_v2` to the delegation runner with the v2 loader.
7. `configs/matrix.yaml`: cells `deleg2_qwen25_hotpot` (n=100; real, none, wrong, zeroed, real@text) and
   `deleg2_mistral_hotpot` (same, `optional: true`).
8. `scripts/check_deleg2.py`: the per-arm table and paired comparisons (new file).
9. Tests: `tests/test_delegation_v2_layout.py` (scripted CPU session, no model download).

## Decisions I am making (change them if wrong)

- **Early final_answer.** A root that calls `final_answer` before ever calling `llm_query` would end the session with zero
  calls, which is invalid by rule (d). I treat that like the turn-3 case: the answer is undone and the same fixed line is
  appended (counted as nudged). Without this, fast sessions would still be invalid.
- **Gold passages = the supporting-fact titles of the question** (2 passages), in dataset order.
- **Scoring is unchanged** (a session that runs out of turns is wrong). The check script also reports the valid-only view.
- `est_hours` (4.7 and 4.5) come from the old delegation cost model; v2 allows 20 turns, so a smoke run has to measure it.
- Not touched: the old layout's behaviour, `configs/frozen`, anything under `results/`, the running queue.
