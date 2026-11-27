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

**Totals (est.).** Base = 1.0 + 0.6 + 0.6 + 5.6 + 1.5 + 4.1 + 4.2 + 24.5 + 13.2 + 20 = **75.3 h**. With 30% for reruns and failures: **about 98 h**,
which is 7 full GPU days at 14 h. The optional items (P 0.6, text-ids arms 1.8, pilot B slow case +4.2, RLM depth 2 and 3 +14) add up to about 20 h more.
Capacity from 28 Nov to 27 Dec is 30 days x 14 h = 420 h, so **GPU hours are not the limit**. The limits are disk (15 GB free on C: today),
the hours you can spend looking at results between runs, gated access (Llama), and code that does not exist yet (B5, RLM at depth 2 and 3).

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
| Thu 17 Dec to Sun 27 Dec | reserve: reruns of anything that failed, B1 text-ids arms, B5 n=300 for the arms that matter, P | up to 30 h used, the rest idle |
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

These are separate deadlines. They cannot all be met at once: the whole queue needs 7 days, so the only date that matters for the first job is
**about 16 Dec**. Starting after that, something does not fit.

## 4. Risks that stop the queue

- **Disk.** C: has 15 GB free today (`df`, 2026-11-27), down from 27 GB on 26 Nov. Pilot A (10.7 GB) fits barely; pilot B (19.2 GB), the Mistral 2Wiki
  headline cell (19.2 GB) and B5 (11.3 GB) do not, and the Llama download (16 GB) needs a free drive on top. Decide where the pools and the HF cache go
  (`logs/POOL_DISK_OPTIONS.md`) before 29 Nov. A run that fills the disk mid-pool loses that pool and the hours already spent on it.
- **A pool that is not rebuilt.** A pool is valid only for the same model, penalty, prompts, switches and held-out slice (`fingerprint.json`), so
  nothing is shared between jobs 4, 5, 6, 7 except by rerunning the same cell.
- **Slow arms.** Zeroed and random run to the token cap on Mistral (43 to 45 s per question against 9 to 19 s); that is what turns pilot B's 2.8 h into 4.9 h.
- **Not in this queue.** Phase 4 items C1 (mechanism), C2 (graded need), C7 (hop depth), Phase 5 searches and the long-context dataset have no hours
  here. If any of them stays in the paper they need their own estimate; they come out of the 17 to 27 Dec reserve.

## 5. What to cut, in this order

1. P, E and the B1 text-ids arms (about 3 h): nice-to-have controls.
2. RLM depth 2 and 3 and the third RLM model (about 14 h): keep one model at depth 1, text baseline included.
3. Gemma (about 5 h, and an A1 gate): the tiled local/global layers may not suit the cache code anyway.
4. Llama's second dataset (3.5 h).
5. B5 beyond the core n=100 (the n=300 scale-up, up to 11.5 h).
6. Headline cells for the two weakest models (down from 7 to 5 cells, 7 h).

**Never cut:** job 3 (noise baseline R), job 4 pilot A, the B1 pilot, and the Qwen2.5 / Mistral headline cells: the answer to the reviewers rests on them.
