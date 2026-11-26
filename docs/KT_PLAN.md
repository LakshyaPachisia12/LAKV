# KT: Prefill-only knowledge transfer across models

Status: **DROPPED 2026-11-25 (same day).** The user rejected it: it is a
measurement, not a method, and fails "why doesn't the sender just answer?".
Kept for the record; `kt/` code is unused. Current candidate direction: a
receiver-side, input-dependent gate for incoming caches, built on
`lakv/cache_reliance.py` (see decisions log below).
This is the next LAKV project after the current paper. It is separate from
the `lakv/` relay pipeline and lives in `kt/`.

## The one research question

A specialist model reads **only the question** (prefill, no decoding). Its KV
cache passes through a **frozen learned bridge** into a **different** model,
which answers. Does the receiver's answer follow facts stored in the
**specialist's weights**, including facts the bridge never saw and facts the
specialist learned after the bridge was frozen?

What is new: not the bridge (C2C exists), but a causal test of whether
cross-model latent communication carries *weight-stored knowledge* rather than
prompt context. Latent Cache Flow (2605.22863), Dense Latent Communication
(2606.13594), Octopus, When Latent Agents Lie, and KITE all transfer only
prompt-derived information (verified by reading them, 2026-11-25).

## Architecture (first prototype: one sender, one receiver, one bridge)

```
Question ──► SENDER  Qwen2.5-1.5B-Instruct + fact LoRA (frozen), prefill only
        │        │ KV cache
        │        ▼
        │     BRIDGE (C2C-style projector: own KV + gate * projected)
        │        ▼
        └──► RECEIVER Qwen3-0.6B (frozen, never sees the facts) ──► answer
```

Not in the first prototype (extensions only if the core result holds):
relevance gate, multi-specialist fan-in, abstention, contrastive losses.

## Experiments

| # | Question | Key control | Kill / pivot if |
|---|---|---|---|
| E1 | Does the specialist know its facts? | Base model, same questions | Specialist < 60% on held-out QA after one data fix |
| **E2** | Are facts linearly readable from the question-only **K/V** (no bridge)? | Same probe on base model's cache (identical text) | Specialist probe ≈ base probe at all layers/positions → pivot to backup |
| E3 | Does a bridge transfer facts for held-out people? | Receiver alone; base sender + bridge | Held-out ≈ receiver-alone |
| **E4** | Swap test: does the answer follow the sender's weights? | Sender v1 vs v2 (different values), same bridge | Answer doesn't change with the sender |
| E5 | Facts learned after the bridge was frozen | Bridge not retrained | Large drop vs held-out |
| E6 | Question-only KV vs answer-conditioned KV vs text | Text = upper reference | (descriptive) |
| E7 | Composition (fictional person → real city → country) | Text baseline | Only the trained question format works |
| E8 | Corrupted / irrelevant caches | Zero the **projected term only** | (motivates backup) |
| E9 | Full cost: wall-clock, memory, FLOPs, bytes | Text | (descriptive) |

Statistics: ≥1000 held-out questions per condition, paired McNemar + bootstrap
CI (`lakv/stats.py`), TOST for any equivalence claim (to add), Holm correction,
3 seeds.

## Roadmap

| Phase | Weeks | Deliverable | Acceptance |
|---|---|---|---|
| 0 Env + audit | 0.5 | `peft` installed; C2C single-GPU dry run; Finding 17 fixed in paper | C2C trains 50 steps on one 4090 |
| 1 Data + specialist | 1–1.5 | `kt/make_facts.py`, `kt/train_specialist.py`, `kt/eval_knowledge.py` (E1) | Specialist ≥80% on held-out QA, base ≈ chance |
| 2 Cache readability | 2 | Probe script (E2), layer × position heatmap | Clear specialist-vs-base gap, or pivot |
| 3 Transfer + failure | 3–4 | Bridge trained on group A, tested on B; M1/M2/M3 | Real gap identified |
| 4 Method | 5–6 | Swap-trained bridge; E4 | Swap accuracy significantly above plain-loss bridge |
| 5 Evaluation | 7–8 | E5, E7, E9, second sender family, 3 seeds, ablations | Main claims p<0.05 with CIs |
| 6 Write-up | 9–10 | Paper → COLM 2027 or NeurIPS 2027 | — |

**Backup direction (if E2 fails):** robust latent fan-in on the existing
same-model fan-in code (`lakv/recursive_pipeline.py`): an aggregator that uses
relevant children's caches and ignores irrelevant ones (children holding only
distractor passages). Motivated by our own data (fan-in 40% → 6% under
mismatched content).

## Data design (`kt/data/facts.json`)

- 2000 fictional people (`qa_train` 1000 / `qa_eval` 1000) + 500 `late` people
  held back entirely for E5.
- 4 categorical attributes: birth city (real cities, country stored for E7),
  university, employer, field of study.
- Each person has an alternative value set (`attrs_alt`) for the E4 swap test.
- 10 biographies per person (shuffled sentence order, 5 paraphrases per
  attribute); QA pairs (3 templates per attribute). Training uses biographies
  for all non-`late` people plus QA only for `qa_train` people, so `qa_eval` QA
  measures whether the knowledge is extractable (Physics of LMs 3.1).

## Notes / decisions log

- 2026-11-25: Direction chosen after literature review. Option B (knowledge-
  aware specialist selection via internal-state probes) judged mostly covered
  (2509.10625, 2603.20895, 2602.11877, ReLope 2603.24787). Efficiency vs text
  judged too weak alone (answers are 3–5 tokens).
- 2026-11-25: **Finding 17 (C2C causal audit) artifact.** C2C's projector
  returns `target + gate * scale * projected`
  (`C2C_external/rosetta/model/projector.py:1009`), and the audit script zeroes
  that whole output (`C2C_external/lakv_pipeline_c2c_audit.py:83-84`), which
  also deletes the receiver's own prompt cache. So "real 60% → zeroed/random
  0%" does not show the channel is load-bearing. The valid part is
  real ≈ mismatched ≈ no_comm. Must be corrected in the paper before
  submission. A correct zeroed condition returns `target` unchanged.
- 2026-11-25: KT dropped (see status). Added `lakv/cache_reliance.py` +
  `--measure_cache_reliance` (run.py): per example, the last agent's answer
  with vs. without the relayed cache, teacher-forced log-prob gain, and
  attention mass on cache positions. Motivation: with
  `receiver_sees_passages=True` (default), `A` 56% ≈ `single_agent` 57%, so
  accuracy cannot show the cache was used. Next candidate method: an
  input-dependent receiver-side gate (C2C's gate is input-independent at
  inference: `key_gate = (key_gate_logit > 0)`,
  `C2C_external/rosetta/model/projector.py`). The Lie paper's (2606.28958)
  sanitizer failure is under a detector-aware ADVERSARIAL attack, so it does
  not by itself show the honest-irrelevant-cache problem is hard.
