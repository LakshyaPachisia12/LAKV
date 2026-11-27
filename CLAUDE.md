# CLAUDE.md: KV-cache relay audit (ARR resubmission)

Read this file first. Then read `PLAN.md` for the task list.

The previous 1,200-line project reference (findings 1-20, compression work,
known issues) is kept in `docs/CLAUDE_LEGACY.md`. Use it for history only.
Where it disagrees with this file, this file wins.

## Project

Paper: "Worse Than Silence: Auditing KV-Cache Relay Between LLM Agents"
(ARR October 2026, submission #6698). The title is being replaced, because
the clean experiments do not support "wrong cache is worse than no cache".

Team: Blitz (Lakshya Pachisia), Laxman Srivastava, Manit Bohra, Pragathi
Panchangam. Supervisor: Dr. Shylaja S.S., PES University.

Goal: resubmit to ARR by **4 Jan 2027**, with the reviewer problems fixed and
new findings added. Fallback: a Q1 journal.

## What the audit does

Several copies of one LLM work in a chain (or fan-in, or RLM delegation) and
pass a KV cache to the next agent. We change ONLY the cache at the relay
point and compare accuracy on the same questions (paired). Source passages
are hidden from the receiver, so the cache is the only route for the facts.

Conditions: real, none, wrong (from another question, length-matched),
zeroed, random, and damaged real caches (pad, fill, trunc), each with and
without an attention mask over the damaged positions.

## Rules you must follow

1. Work on a new branch named `exp/<short-description>`. Never commit to
   `main` or to an existing branch.
2. Do not trust the old pipeline until gate A1 (cache = text) passes. See
   `PLAN.md`.
3. Every run logs, per question: the exact prompt for every agent, the
   output, the 0/1 score, seed, model name, package versions and the git
   commit. Use JSONL. Tables and plots are produced from the logs by a
   script. Never type numbers by hand.
4. Statistics: paired exact McNemar test from the discordant counts,
   bootstrap 95% CIs. Always print the discordant counts. Report timeouts
   two ways (counted as wrong, and excluded).
5. Keep code simple and readable. No dense one-liners and no clever
   expressions. One function does one thing.
6. Write a unit test or a small check for every new component before
   building on it. Do not start step N+1 until step N's test passes.
7. Hyperparameter search (grid, Optuna): tune on the dev split only, report
   on the test split. The wrong, none, zeroed and random arms are never
   tuned. The text baseline gets the same tuning budget as the cache arms.
   Report all trials.
8. If a result looks surprising, check the harness first, not the claim.
9. Say clearly when something was not verified. Never present an assumption
   as a result.
10. The user runs all GPU and long-running commands. Hand back the exact
    command. CPU-only checks (tests, reading result JSON) are fine to run.
11. Tests never use the GPU. Every pytest run sets `CUDA_VISIBLE_DEVICES` empty and deselects
    `tests/test_cache_relay_parity.py::test_native_vs_lakv_cache_relay_parity`, the one test that loads a real
    model on CUDA (about 14 GB). Only the user runs that test, by hand. No new test may load real weights or
    touch CUDA; tiny random-weight models on CPU only (tokenizers may be loaded if cached, never weights).
    A full run: `CUDA_VISIBLE_DEVICES= python -m pytest tests -q -p no:cacheprovider --deselect tests/test_cache_relay_parity.py::test_native_vs_lakv_cache_relay_parity`.

## Verified results so far (old pipeline, hidden-passage chain)

Accuracy (%) for real / no cache / length-matched wrong cache.

| Model, dataset | Real | None | Wrong | Paired n |
|---|---|---|---|---|
| Qwen2.5-7B HotpotQA n=100 | 51.1 | 19.6 | 19.6 | 92 |
| Qwen2.5-7B HotpotQA n=300 | 50.7 | 17.4 | 13.9 | 288 |
| Qwen2.5-7B 2Wiki | 45.3 | 25.3 | 24.2 | 95 |
| Mistral-7B HotpotQA | 50.6 | 23.6 | 14.6 | 89 |
| Mistral-7B 2Wiki | 35.2 | 26.4 | 15.4 | 91 |
| Qwen3-8B HotpotQA | 60.9 | 21.8 | 18.4 | 87 |
| Qwen3-8B 2Wiki | 56.5 | 21.7 | 21.7 | 92 |

Headline on all 300 Qwen2.5 HotpotQA questions: real 51.7 vs none 18.7
(+33 points).

- These numbers must be reproduced on the new or checked pipeline (gate A2)
  before they go in the paper.
- Why paired n is below n (for example 92 of 100) is not yet confirmed.
  Probably missing length-matched donors. Check it.

## Do not quote

- 80.1% "Config D" (never reproduced).
- "430 tests", "20/20", "12,576" (old deck numbers, unverified).
- The old padded wrong-cache result (7.6%) as evidence that a wrong cache is
  worse than none. It was mostly a padding artifact.
- Any number from the stub in the hyperparameter search code. Those are fake.

## Known mechanism notes (hypotheses, test before claiming)

- A zeroed key scores 0, not "ignore", so softmax still gives it weight and
  the zero value dilutes the output.
- Qwen2.5 puts about 42-46% of last-token attention on zeroed slots.
  Qwen3-8B puts only about 0.8-2%. The cause is unproven (q_norm/k_norm is
  one hypothesis).
- Not yet tested: fill versus information loss (trunc15 versus fill15 with
  mask).

## Related work to credit, and not overstate

- Cheng et al. (2608.04893): causal audit of LatentMAS, C2C and KVComm.
  Already has zero, deranged and random arms, a receiver-only baseline, and
  n=500 with several seeds.
- Zhang & Emu (2607.26773): wrong-versus-none changes sign with the model.
- Baquero & Brito (2607.01308): merge-order effects, cache size versus text.

Our novelty must come from the mechanism and mask fix, graded need, per-hop
controls in 3+ agent chains, RLM delegation, and more models. It cannot come
from the four conditions themselves.

## Reviewer problems to fix (summary)

- Content-matched text control (the same donor evidence as text and as
  cache).
- The no-cache prompt must use the identical template.
- Exact prompts in the appendix.
- Recompute stats from discordant counts, with timeouts handled.
- Isolate the fan-in deficit.
- Larger n, more models and datasets.
- Qwen3 in thinking and non-thinking mode.
- Timing evidence.
- Code and log release.

## Repo layout

Target layout (none of these folders exist yet):

```
harness/      relay code, controls, scoring (small, tested)
configs/      one config file per experiment
tests/        cache_equals_text, controls, stats
logs/         JSONL, one line per question per run
results/      tables and plots made by scripts from logs
search/       hp_common.py, sweep_grid.py, search_optuna.py, plot_results.py
```

Where things are today (old pipeline, this branch, checked 2026-11-26):

| What | Where |
|---|---|
| CLI entry point | `run.py` |
| Chain pipeline, relay, `PipelineConfig` | `lakv/pipeline.py` |
| Named configs, audit suffixes, hide configs | `lakv/evaluator.py` |
| Audit conditions (zeroed, random, mismatched, pad and length-matching) | `lakv/causal_audit.py` |
| Damaged-cache controls (pad, fill, trunc) | `lakv/cache_corruption.py` |
| Passage hiding, need curve | `lakv/necessity_curve.py`, `lakv/regions.py` |
| Fan-in | `lakv/recursive_pipeline.py`, `scripts/recursive_poc_check.py` |
| RLM delegation | `lakv/rlm_repl_kv.py`, `scripts/rlm_repl_kv_check.py` |
| Text-relay baseline | `lakv_v2/pipeline/text_agent.py` |
| Stats (McNemar, bootstrap) | `lakv/stats.py` |
| Run metadata (versions, commit) | `lakv/run_metadata.py` |
| Old cache round-trip check (GPU; not the same as A1) | `tests/test_cache_relay_parity.py` |
| Old results and claims tables | `results/`, `runs_reports/claims_table_v5.md`, `runs_reports/claims_table_verified.md` |
| Paper | `docs/latex/main_v9.tex` |

The search scripts (`hp_common.py`, `sweep_grid.py`, `search_optuna.py`,
`plot_results.py`) are not in this repo yet. Copy them in at Phase 5.

## Hardware

- One RTX 4090 (24 GB). Agents share one set of weights.
- 7-8B models in bf16 fit one at a time. Two different 8B models at once do
  not fit. Use 4B-class models for mixed-model runs.
