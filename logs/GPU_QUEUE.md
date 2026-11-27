# GPU queue, 28 Nov 2026 to 4 Jan 2027

Written 2026-11-27. Nothing here was run. **Every hour figure is an estimate (est.)** unless it says "measured". The unit is 11 s per
question per arm (smoke timing; saved n=100 cells ran at 7 to 10 s, `logs/V2_PILOT_PLAN.md`), plus 0.3 h to build a donor pool of 100 chains,
plus 15% for slow questions and model loading. One RTX 4090, 14 usable hours a day. The repetition-penalty 1.0 rerun is done and is not queued.

## 1. The queue

| # | Job | GPU h (est.) | Peak disk | Needs first | Decides |
|---|---|---|---|---|---|
| 1 | **A1 noise floor + A1 v2, Mistral** (`scripts/a1_noise_floor.py`, `scripts/a1_cache_equals_text_v2.py`, n=50, about 10 s per question per arm) | 1.0 | under 1 GB (no pool) | nothing | whether the A1 "cache equals text" gate can be reported per model, and how much of a text-vs-cache gap is numerics |
| 2 | **End-of-turn token test** (`scripts/eot_token_test.py`, n=100, 2 arms; 33 min, from `logs/GPU_RUN_PLAN.md`) | 0.6 | under 1 GB | nothing | whether the stop token explains part of the real-vs-text gap (D3 / D7 wording in the paper) |
| 3 | **Noise baseline R** (`scripts/rep_penalty_rerun.py`, penalty 1.05, real + none, n=100; `logs/NOISE_BASELINE.md`) | 0.6 | under 1 GB | nothing | how many answers flip on a pure rerun, so every later difference is read against it. **Run before any v2 comparison.** Optional P (penalty 1.04): +0.6 |
| 4 | **v2 pilots n=100**, A = Qwen2.5 HotpotQA, B = Mistral 2Wiki (7 arms each, `logs/V2_PILOT_PLAN.md`) | A 2.8, B 2.8 (up to 4.9 each if zeroed and random run to the token cap) = **5.6, worst 9.8** | A 10.7 GB, B 19.2 GB (est., with `--pool_hop2_only`, pool deleted after the wrong arm) | 3 | whether the v2 bundle is the protocol for all later cells |
| 5 | **B1 pilot n=100** (4 arms, command in the B1 report), then **B1 n=300** | pilot 1.5 (1.8 with margin); n=300: 4 x 300 x 11 s + 0.3 = 3.6, **4.1 with margin** | 10.7 GB (est.) each | 3; the D4 wording decision (pilot uses `--d4_wording b1`) | whether the real-cache vs real-text gap is channel or content; pilot shows if stream ids round-trip on REAL generations (`b1_relay` cache_len vs text_len) |
| 6 | **B5 core, n=100** (fan-in order arms; `logs/B5_DESIGN.md`) | 0.4 pre-pass + 11 arms x 100 x 12.5 s = 4.2 | 11.3 GB (measured for the old pool) | B5 is a DESIGN only: needs code, tests and your approval first | whether the fan-in result is order-bound; which arms to scale to n=300 |
| 7 | **Headline cells n=300 under v2**, 7 cells in `configs/headline_cells.json`, arms real / none / wrong | per cell 3 x 300 x 11 s + 0.3 h pool = 3.1, with margin 3.5; **7 cells = 24.5** | 19.2 GB for a Mistral 2Wiki pool (est.), others 10.7 GB | 3 and 4 (go for v2) | the numbers in the main table |
| 8 | **Llama-3.1-8B and Gemma-3-4B**: A1 v2 gate (1.0 h each) + 2 cells each (HotpotQA, 2Wiki; Gemma about 0.6 of a 7B cell) | 2.0 + Llama 7.0 + Gemma 4.2 = **13.2** | model download 16 GB (Llama) and about 9 GB (Gemma) in addition to a pool | gated Llama access; **disk** (see section 4); 1 and 7's setup | the "5 or more models" claim |
| 9 | **RLM delegation** (C8: n of 300 or more, depth 1 to 3, 3 models, text baseline) | about 20 (low confidence: from 1.7 h per 100 sessions per variant, `logs/V2_PILOT_PLAN.md`, 3 models x 300 sessions x (kv + text), depth 1 only; each extra depth +7) | pool of sessions, size not measured here | 4 | whether the RLM result holds at n=300 |
| 10 | **Hyperparameter search** (Dr. Shylaja). (a) Grid on a dev split, n=100, Qwen2.5 HotpotQA: dose curve 7 levels (7 x 100 x 11 s = 2.1), need curve 4 hidden-gold levels x (real, wrong) = 8 arms (2.4), hop curve chains of 2 to 5 agents x (real, none, wrong) = 12 arms x 100 x 14 s (4.7). (b) Optuna, TPE sampler + median pruner, dev split, for the fair text baseline (max tokens, prompt template, few-shot count): about 40 trials x 100 questions x 7 s = 7.8 h unpruned; the pruner (checked at 25 questions) stops about half the trials early, est. 4.0 h; plus the final n=300 test run (0.6) | grid 9.2 + Optuna 4.6 = **13.8** | grid pools: 10.7 GB (dose, need), hop curve 5-agent pool not measured (est. 16 to 20 GB); Optuna: none (SQLite file, under 10 MB) | the search code is a stub (`PLAN.md` Phase 5): needs `search/` code + tests first; 3 for the dev/test split; never tune the wrong, none, zeroed or random arms | the curves' x-axes and the text baseline's setting, before C1, C2, C7 run on test. **Overlaps with 11, 12, 13**: the grid screens on dev, those rerun the chosen levels on test |
| 11 | **C1 mechanism** (3 models): attention mass on zeroed slots (eager attention, 100 prompts, 1.0 h for 3 models); damage vs fraction zeroed, 7 levels at n=300 on Qwen2.5 (6.4); mask fix on every model, 3 models x 3 arms x 300 (8.3); Qwen3 `q_norm`/`k_norm` test (0.5); trunc15 vs fill15 with mask, 3 models x 2 arms x 300 (5.5) | **21.7** | 10.7 GB (Qwen2.5 pool for the arms that read donors); the mask arms use real caches only; eager attention needs more GPU memory, not disk | 3; the mask code of `feat/mask-relay` merged here (not checked) | why zero-filling hurts and whether the mask recovers it: the core of the mechanism claim |
| 12 | **C2 graded need**: hide 0, 1, 2, all gold passages x (real + 3 donor draws) = 16 arms x 300 x 11 s, Qwen2.5 HotpotQA; interaction tested by logistic regression | **14.7** (a second model adds 14.7) | 10.7 GB (est.), the three draws share one pool | 3; 10 for the levels | whether need (how much the receiver depends on the cache) changes the cost of a wrong cache |
| 13 | **C7 hop depth**: chains of 2, 3, 4, 5 agents, real, none and wrong at every hop position = 4 real + 14 x 2 = 32 arms x 100 x 14 s, n=100 (n=300 only for the arms that matter) | **12.4** | 3-agent 10.7 GB; 4 and 5 agents not measured (est. 16 to 20 GB at 100 donors) | 3; `PipelineConfig.n_agents` exists but the per-hop substitution for chains over 3 is not verified | whether harm compounds with depth |
| 14 | **B3 Qwen3 thinking and non-thinking**: real, none, wrong x 2 modes, n=100; thinking mode with a 6x larger budget (about 6 x the decode time) | non-thinking 0.9 + thinking 5.5 = **6.4** | the Qwen3-8B pool is already 27.2 GB (est.) without thinking; with thinking the cached reasoning is longer, so est. 40 GB or more (not measured): use real and none only, or 50 donors | 3; token budget code | whether the thinking mode changes the cache result |
| 15 | **B6 timing**: per-phase times (prefill, decode, transfer) per hop, cache vs text relay, GPU memory, n=50 x 2 arms x 3 models | **1.0** (3 x 0.3 + warm-up) | none | 3; CUDA-event timing code (does not exist) | the latency claim; the GPU must be otherwise idle |
| 16 | **Long-context dataset** (QuALITY dev or Qasper; size and licence unchecked), Qwen2.5, real, none, wrong, n=300; about 25 s per question (2.3x HotpotQA, est.) | 3 x 300 x 25 s = 6.3 + pool 0.7 = **7.0** | dataset under 1 GB (est.); pool about 3x the HotpotQA tokens = 32 GB at 100 donors, 16 GB at 50 (est.) | loader and scoring code; licence check | whether the finding holds at long context |
| 17 | **2Wiki cells still missing** (Mistral and Qwen3-8B: need curve and region ablation): per model need 3 new levels + region 2 arms = 5 arms x 300 x 11 s | 2 x 4.6 = **9.2** | none (real caches only, no donor pool) | 7 (same cells) | fills the two empty cells of `PLAN.md` Phase 3 |

**Totals (est.).** Jobs 1 to 9: 1.0 + 0.6 + 0.6 + 5.6 + 1.5 + 4.1 + 4.2 + 24.5 + 13.2 + 20 = 75.3 h. Jobs 10 to 17: 13.8 + 21.7 + 14.7 + 12.4 + 6.4 + 1.0 + 7.0 + 9.2
= 86.2 h. **Base total 161.5 h.** With 30% for reruns and failures: **about 210 h, which is 15 full GPU days at 14 h** (it was 98 h and 7 days before jobs 10 to 17).
The optional items (P 0.6, text-ids arms 1.8, pilot B slow case +4.2, RLM depth 2 and 3 +14, a second model for C2 +14.7) add up to about 35 h more.
Capacity from 28 Nov to 27 Dec is 30 days x 14 h = 420 h, so the queue uses half of it on paper, but with analysis days in between it fills the calendar
to about 24 Dec (section 2) and leaves **no room for a failed big job**. The limits are disk (24 GB free on C: today; section 6), the hours you can spend
looking at results between runs, gated access (Llama), and code that does not exist yet (B5, the search code, B6 timing, hop chains over 3 agents, RLM depth 2 and 3).
Jobs 10 to 13 overlap: the dev grid (10a) and C1, C2, C7 run the same arms on two splits; merging them would save about 9 h (section 5).

## 2. Calendar (dates are the earliest plan; every day assumes you read the previous result first)

| Date | GPU work | Hours |
|---|---|---|
| Sat 28 Nov | jobs 1, 2, 3, then pilot A (job 4) | about 6 |
| Sun 29 Nov | pilot B (needs the disk fix, section 4), B1 pilot (needs the wording decision) | about 5 to 7 |
| Mon 30 Nov | no GPU: author response is due | 0 |
| Tue 1 Dec | read pilots A, B and B1; decide v2 go / no-go; B1 n=300 | about 5 |
| Wed 2 Dec to Fri 4 Dec | headline cells 1 to 3 (job 7); B5 code and tests meanwhile (CPU) | about 10 per day |
| Sat 5 Dec to Mon 7 Dec | headline cells 4 to 7 | about 14, 10, 0 |
| Tue 8 Dec | B5 core n=100 (if the code is approved and tested) | about 5 |
| Wed 9 Dec to Fri 11 Dec | Llama and Gemma: A1 gates, then the 4 cells | about 13 |
| Sat 12 Dec to Wed 16 Dec | RLM at n=300 (depth 1, 3 models; deeper only if time) | about 20 |
| Thu 17 Dec to Fri 18 Dec | job 10: grid on dev (9.2) and the Optuna search (4.6); search code written and tested on CPU before | about 14 per day |
| Sat 19 Dec to Mon 21 Dec | jobs 11 (C1) and 12 (C2) | about 14 per day |
| Tue 22 Dec to Wed 23 Dec | job 13 (C7), job 17 (2Wiki missing cells) | about 14 per day |
| Thu 24 Dec | jobs 14 (B3), 15 (B6), 16 (long context), whichever survive the cut | about 14 |
| Fri 25 Dec to Sun 27 Dec | **the only reserve left**: reruns of anything that failed, B1 text-ids arms, P | up to 3 x 14 h, no more |
| 28 Dec to 4 Jan | **writing only, no new GPU job** | 0 |

## 3. Last start day per job (from 26 Dec, results in by then; start = 26 Dec minus the days the job needs at 14 h with 30% margin)

| Job | Days needed (with margin) | Last start | Why it should start much earlier |
|---|---|---|---|
| 1, 2, 3 | under 1 each | 25 Dec | 3 gates 4 and 5; 1 gates the A1 paragraph |
| 4 (both pilots) | 1 | 25 Dec | it gates job 7 (4 days): job 4 must start by **17 Dec** at the latest, in practice 28 Nov |
| 5 (B1 pilot + n=300) | 1 | 25 Dec | the pilot decides whether n=300 is worth it; pilot by 12 Dec |
| 6 (B5 core) | 1 | 25 Dec | code first (about 2 to 3 days of work) |
| 7 (7 headline cells) | 3 days | 22 Dec | the main table; start by 3 Dec in practice |
| 8 (Llama, Gemma) | 2 | 24 Dec | access and disk can block it for days |
| 9 (RLM) | 2 (depth 1) | 24 Dec | needs time to read transcripts, not just to run |
| 10 (grid + Optuna) | 2 | 24 Dec | but 11, 12, 13 need its levels: start by 15 Dec |
| 11 (C1) | 2 | 24 Dec | the longest of the new jobs (21.7 h); start by 19 Dec at the latest |
| 12 (C2) | 2 | 24 Dec | |
| 13 (C7) | 1 | 25 Dec | code for chains over 3 agents first |
| 14 (B3) | 1 | 25 Dec | disk (section 6) |
| 15 (B6) | 1 | 25 Dec | needs an idle GPU |
| 16 (long context) | 1 | 25 Dec | dataset, licence and loader first |
| 17 (2Wiki cells) | 1 | 25 Dec | |

These are separate deadlines. They cannot all be met at once: the whole queue needs 7 days, so the only date that matters for the first job is
**about 16 Dec**. Starting after that, something does not fit.

## 4. Risks that stop the queue

- **Disk.** C: showed 15 GB free earlier on 2026-11-27 and 24 GB later the same day (27 GB on 26 Nov): it moves, because the gpu-* worktrees write to the
  same drive. There is no second drive. The Mistral and Qwen3-8B HotpotQA pools (26.0 and 27.2 GB) and the Llama download plus its pool do not fit
  at 24 GB. Section 6 lists which jobs are blocked and what the queue needs at once. A run that fills the disk mid-pool loses that pool and the hours already spent on it.
- **A pool that is not rebuilt.** A pool is valid only for the same model, penalty, prompts, switches and held-out slice (`fingerprint.json`), so
  nothing is shared between jobs 4, 5, 6, 7 except by rerunning the same cell.
- **Slow arms.** Zeroed and random run to the token cap on Mistral (43 to 45 s per question against 9 to 19 s); that is what turns pilot B's 2.8 h into 4.9 h.
- **New code needed before jobs run:** the search code (10), the per-phase timer (15), chain substitution over 3 agents (13), the long-context loader (16),
  the B5 arms (6). Each is days of work; none is written. A job whose code is late loses its slot, not the whole queue.
- **Still not in the queue:** C3 to C6, C9 to C11 (stretch), the QuALITY/Qasper licence check, GSM8K as a negative control, and Qwen3-4B (listed in `PLAN.md` Phase 3).

## 5. What to cut, in this order

1. P, E and the B1 text-ids arms (about 3 h): nice-to-have controls.
2. The dev-split grid of job 10a (9.2 h): plot C1, C2, C7 as the curves instead. Keep the Optuna search (4.6 h): it is what Dr. Shylaja asked for
   and the text baseline's setting must be tuned on dev, never on test.
3. RLM depth 2 and 3 and the third RLM model (about 14 h): keep one model at depth 1, text baseline included.
4. C7 depth 5 and the per-hop wrong arms at depth 4 and 5 (about 6 h, est.): keep chains of 2, 3 and 4.
5. B3 thinking mode (5.5 h) and the long-context dataset (7.0 h): both have a pool that does not fit the disk today.
6. Gemma (about 5 h, and an A1 gate): the tiled local/global layers may not suit the cache code anyway.
7. C2 donor draws from 3 to 1 (saves 7.4 h) and C1's trunc15 vs fill15 arms (5.5 h).
8. Llama's second dataset (3.5 h); B5 beyond the core n=100 (up to 11.5 h); headline cells for the two weakest models (7 h).

Cuts 1 to 5 together save about 45 h (est.), bringing the base total from 161.5 h to about 117 h (about 152 h with margin, 11 GPU days).

**Never cut:** job 3 (noise baseline R), job 4 pilot A, the B1 pilot, and the Qwen2.5 / Mistral headline cells: the answer to the reviewers rests on them.

## 6. Disk plan (all sizes est. unless "measured"; `df` on 2026-11-27 showed 24 GB free on C:, the only drive)

HF cache: 189 GB, of which the queue needs about 48 GB today (Qwen2.5-7B 16, Mistral-7B 14, Qwen3-8B 16, HotpotQA and 2Wiki about 2). Not downloaded yet but queued:
Llama-3.1-8B-Instruct about 16 GB, Gemma-3-4B about 8.6 GB, the long-context set under 1 GB.

- **Pools** live in `C:/Users/Student5/Projects/LAKV_runs/pools/<job>/`, one directory per job, built with `--pool_hop2_only`, and **deleted by the run itself**
  (`--delete_pool_after_cell`) once every arm that reads them is saved. Nothing is kept between jobs (a pool's fingerprint makes it unusable by another job anyway).
- **Peak disk per job (pool + results):** 1, 2, 3: under 1 GB. 4A: 10.7. 4B: 19.2. 5: 10.7. 6: 11.3 (measured, no option 1 for fan-in). 7: Qwen2.5 cells 10.7,
  Mistral HotpotQA 26.0, Qwen3-8B HotpotQA 27.2, Mistral 2Wiki 19.2, Qwen3-8B 2Wiki 20.5. 8: Llama 16 + pool 26, Gemma 8.6 + pool about 26 (4 KV heads x head dim 256 x 34 layers). 9: not measured.
  10: 10.7 (dose, need), hop curve 16 to 20. 11, 12: 10.7. 13: up to 20. 14: over 27 (see row). 15, 17: none. 16: 32 (16 at 50 donors).
- **Blocked at 24 GB free:** 7 for Mistral HotpotQA and Qwen3-8B HotpotQA (26.0, 27.2); 8 (Llama needs 16 + 26, Gemma about 35 with its pool); 14 with wrong arms; 16 at 100 donors; 13's deep chains (unmeasured).
  Fit but barely (under 5 GB of margin): 4B (19.2), 7 Mistral 2Wiki (19.2), 7 Qwen3-8B 2Wiki (20.5).
- **Free space the whole queue needs at once** (the worst moment, run in the order above with every pool deleted after use): the largest pool 27.2 GB + Llama and Gemma
  weights 24.6 GB + under 1 GB of results and datasets = **about 53 GB (est.)**, if both models are already downloaded when the Qwen3-8B HotpotQA pool is built; about 42 GB if Gemma is
  downloaded only after that pool is gone. There is 24 GB. The shortfall is 18 to 29 GB.
- **What is not needed by the queue (141 GB, nothing was deleted or moved):** `datasets--sigcp--hardtests_tests` 120 GB (not used by anything here), Phi-3.5-mini 7.2
  (dropped), Qwen2.5-3B 5.8, Qwen3-1.7B 3.8, Qwen2.5-1.5B 2.9 (the finished fp32 A1 checks), C2C_Fuser 1.2, hub `blobs` 1.8 (not matched to a model here),
  MuSiQue 0.5 (two copies), LaBSE and small stubs. Your decision: deleting the first group except the 120 GB frees about 23 GB, which is not enough alone;
  the 120 GB entry is what makes the queue fit.
- **Old pools on C: (not touched):** `LAKV_runs/pools/fanin_lm2` 11 GB and `fanin_probe` 2.3 GB (pre-D3, no fingerprint: invalid for B5, which rebuilds its pool),
  `rlm_probe` 40 MB, `rep1p0_q25_hotpotqa_h2` (belongs to `gpu-rerun-h2`).
