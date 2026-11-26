# Phase 0 log audit (2026-11-26)

All numbers are in `logs/AUDIT_generated.md` and `logs/audit_headline_cells.json`. Both are
made by `python scripts/audit_logs.py` from the run files listed in
`configs/headline_cells.json`. This file states what the audit found, in words only, so it never
disagrees with the generated tables.

## Verdict

The headline cells can be used for the comparisons we already report. They cannot be used for
the prompts appendix or for per-question provenance. New runs must log those things.

## What is there

- **Every cell of CLAUDE.md's "Verified results" table reproduces from the saved per-question
  results.** All seven cells match to one decimal: real, none, wrong and paired n (section 1 of
  the generated file).
- **Discordant counts for real/none, real/wrong and wrong/none** are now printed for every cell.
  They are the input for B4.
- **Per-question outcomes** (score, predicted answer, raw final answer, each hop's output text,
  hop stats, audit logs with donor identity and length ratio) exist for every scored question in
  every arm.
- **Same questions in all arms:** the question text under each index is identical across the
  three arms of every cell, including cells whose arms come from different run folders.
- **Model attribution:** the layer count in every arm matches the cell's model (28 / 32 / 36).
- **Run-level metadata** (git commit, clean working tree, torch/transformers versions, decoding
  settings, dataset provenance) exists for every arm except one (next section).

## What is missing

1. **Exact prompts are not logged per question, for any agent, in any arm.** They can be
   rebuilt from the code at the recorded commit plus the saved question text, because the chat
   template is deterministic. But that rebuild is an assumption until it is checked against one
   live run. A1's `rows.jsonl` now logs them (decoded `agent_prompts`).
2. **Seed, model name, package versions and git commit are not in the per-question rows.** They
   exist only at run level, and resumed runs spread them over several `run_metadata*.json` files.
   Recorded seeds are `global_seed = None` (greedy decoding, so no sampling seed applies) and
   `audit_donor_seed = 0`.
3. **The Qwen2.5 HotpotQA n=100 "none" arm (`results/run_20261011_122408`) has no run metadata
   at all**: no commit, versions or decoding settings. Its model is inferred from the layer
   count only. It is the oldest file in the table. Either replace it with the n=300 run's first
   100 questions (same questions) or rerun it. The n=300 cell does not have this problem.
4. **The three arms of a cell were often run at different commits** (for example
   `793eb4c`/`9ac93f2` for real and none, `c0802cb` for the length-matched arm). The code
   between those commits should not change the real or none arms, but that is not verified.
   The identity checks in `runs_reports/final_report13.txt` (20 of 20 identical reruns) support
   it, but only for 20 questions per cell.

## "100 (92)": why paired n is below n (explained)

It is the length-matched wrong arm. A question is skipped when no donor in the pool has a cache
within ±5% of the question's own cache length (`skip_reason = "no donor within 5% of target
length"`, logged per question with the nearest donor's length). No other reason occurs in any
cell. Skipped questions are dropped from all three arms, so the real and none columns in the
table are over the paired questions, not over all n. Skips are not random: they are questions
whose cache length is unusual for the pool. They come from both tails, with short caches
somewhat more often than long ones in every cell. I checked the skipped target lengths against
each cell's median. So the paired subset is slightly biased toward typical-length questions. This
should be stated in the paper. A larger pool or a wider tolerance (reported separately) would
reduce it.

## Timeouts

No hop in any headline arm reaches the 512-token cap. The longest Reasoner output in the n=300
cell is just under it (re-tokenized, so approximate; see section 4 of the generated file). So
"timeouts counted as wrong" and "timeouts excluded" give the same numbers for the hidden chain.
This does not carry over to RLM delegation, where turn-budget timeouts are common. B4 must
handle them there.

## Things found while auditing (not yet tested)

- **Prompt/condition mismatch, visible in the saved text.** In the no-cache arm, the Verifier
  has no context, yet its output says the draft answer "is directly supported by the context
  passages provided". The Verifier and Finalizer system prompts assume content that is absent
  under the none condition. This is the reviewers' point; B2 fixes it.
- **Repetition-penalty asymmetry between arms.** With `repetition_penalty = 1.05`, a receiver
  that gets a cache decodes through `generate(input_ids=<first answer token>)`. So its own
  prompt is never penalized, and its first token is not penalized at all. A receiver with no
  cache uses `generate(input_ids=<full prompt>)`, so its prompt tokens are penalized. That is a
  difference between the real and none arms other than the cache. This comes from reading
  `lakv/pipeline.py` and how HF applies the penalty. Its effect on accuracy is unmeasured: in the
  3-question fp32 check it changed nothing. Test it before B2: rerun real/none at
  `repetition_penalty = 1.0`, or penalize the same tokens in both arms.
- **Missing end-of-turn token in the relayed cache.** A sender's final sampled token (its
  `<|im_end|>` when it stops normally) is never fed back. So the receiver's context reads
  `...answer<|im_start|>system...` with no turn end in between. The text arm of A1 uses the same
  stream, so this does not break cache = text, but it is a malformed chat layout. Record it in
  the prompts appendix, and decide in B2 whether to append the end-of-turn token.

## Qwen2.5 n=100 no-cache arm without metadata (run_20261011_122408)

Generated by `python scripts/compare_nocache_runs.py` (appended, not hand-typed).

Compared `results/run_20261011_122408/experiment_results.json` with questions 0-99 of `results/v13_n300/experiment_results.json`, config `A_nopass_audit_dropped`.
The old file has run metadata: False.

| Check | Value |
|---|---|
| Questions in old / new (first 100) / shared | 100 / 100 / 100 |
| Same question text | 100 |
| Same output on every hop (Reasoner, Verifier) | 100 |
| Same final raw answer | 100 |
| Correctness labels that differ | 0 |
| Accuracy, old run | 20/100 |
| Accuracy, n=300 run's first 100 | 20/100 |

Code check. No commit existing when the old run started contains the hidden-chain
or dropped code: the last commit before 2026-10-11 12:24 is `b5d2316 2026-10-06 23:16:24 +0530`, and it
contains that code: False. So the old run used uncommitted code, which cannot be
checked directly. The closest checkable version is the first commit that contains the code
(`f17c136`), compared with the n=300 run's commit (`c0802cb`):

| Code block in lakv/pipeline.py | Found in both | Identical |
|---|---|---|
| PROMPT_SETS['hotpotqa'] (system prompts) | True | True |
| default generation_kwargs (greedy, repetition_penalty) | True | True |
| intermediate_max_new_tokens | True | True |
| final_max_new_tokens | True | True |
| _question_only (what a hidden-setting receiver sees) | True | True |
| _should_inject_kv (how 'dropped' skips the cache) | True | True |

Reading: if every output is byte-identical, the old file and the n=300 run's first 100
questions are interchangeable for analysis. The paper can cite the n=300 run's arm (which has
full metadata) instead of the metadata-less file. That is an equivalence of outputs. It does
not prove that the uncommitted code was the same in every respect.
