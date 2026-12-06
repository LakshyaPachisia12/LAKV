# Plan: ARR resubmission (deadline 4 Jan 2027)

Written 2026-12-06. **Updated 2026-12-06 (later): decision to strengthen paper 1 with two pieces first planned for
paper 2.**
- The **fan-in fix**, which is conditional on a go/no-go screen.
- The **zero-key mechanism**.

Receiver-aware layer selection is dropped: KITE (arXiv 2610.08820) already does it. What is left of paper 2 is in
`PLAN_PAPER2_RECEIVER_AWARE_RELAY.md`.

Where the work lives:
- The matrix (protocol v2) runs from `C:\Users\Student5\Projects\LAKV_wt\matrix-runner`.
- The fan-in merge arms run from `C:\Users\Student5\Projects\LAKV_wt\paper2-fanin` (branch `paper2/fanin-merge`,
  built on `exp/rlm-v2`: same protocol, harness and frozen settings as the matrix).
- Results: `results\matrix\<cell>\<arm>.jsonl`. Per-question logs: `logs\run_condition\<model>_<hash>\`.
- Paper-ready entries: `docs/reassessment/RESULTS_LOG.md` (R-009, R-010). Running notes: Google Doc "Causal Audit
  Results 2".

All commands below assume this, in PowerShell:
```powershell
$py = "C:\Users\Student5\Projects\LAKV\.venv\Scripts\python.exe"
```
Run one GPU job at a time.

## 1. The paper's three contributions

The reviewers' main complaint was novelty: the paper read as an empirical extension of Cheng et al. and others.
The revision answers with **diagnosis plus fix**, not only an audit.

1. **Content-matched relay: the same answers at a fraction of the prefill (R-011).**
   - When text carries the same material (B1), cache and text are tied: Qwen2.5 56.7 vs 56.3, 2Wiki 45.0 vs 45.3,
     Mistral 49.3 vs 49.3. This answers the confound all three reviewers named.
   - On its own the tie is close to an identity (the B1 text arm re-reads the cache's own token stream). The finding
     is the cost: 95-96% identical final answers while the receivers prefill **17-22x fewer tokens** (Qwen2.5 228 vs
     3,827, Mistral 177 vs 3,963 per question).
   - The cheaper message-style text arm loses 4-8 points because it drops the passages the cache carries.
   - Latency is claimed only after the controlled timing run (row 5 below).
2. **Mask, don't zero, with a mechanism.** Zero-filling caused most of the layer-dropping losses: +27 points Mistral
   and +19 Qwen2.5 recovered by masking, none on Qwen3 (R-004 to R-007). Qwen3 treats a zeroed relay as no relay
   (R-010). The attention-mass experiment explains why the models differ.
3. **Where KV relay breaks: fan-in.** Separately built caches do not combine. The aggregator reads mostly the last
   child (Qwen2.5: cache 35.3 vs text 48.7). If the screen passes, re-reading the children's conclusions over the
   merged cache repairs it, with its cost reported. If not, this stays a diagnosed limitation.

## 2. Where we are (6 Dec 2026)

| Cell | Model | Status |
|---|---|---|
| chain_qwen25_hotpot, chain_qwen25_2wiki | Qwen2.5 | done |
| chain_mistral_hotpot | Mistral | done |
| chain_qwen3_8b_hotpot | Qwen3-8B | done 6 Dec 15:06 (R-010) |
| b1_qwen25, b1_qwen25_2wiki, b1_mistral | Qwen2.5, Mistral | done |
| fanin_qwen25_hotpot, fanin_mistral_hotpot | Qwen2.5, Mistral | done |
| b5_fanin_iso_qwen25, fanin_diag_qwen25 (n=100) | Qwen2.5 | done |
| deleg_qwen25_hotpot | Qwen2.5 | 5 of 6 arms; no power (design problem) |
| longctx_pilot_qwen25 (n=50) | Qwen2.5 | stopped; full cell infeasible on 24 GB |

Tuning is done and frozen for Qwen2.5 (c/448), Mistral (b/128) and Qwen3-8B (b/128).

## 3. Experiments, in order, and what each changes in the paper

| # | Experiment | GPU time | Decision rule (set before the run) | What it changes in the paper |
|---|---|---|---|---|
| 1 | **512-token control**: Mistral and Qwen3-8B, real arm, n=100 | about 1 h | If real at 512 differs from real at 128 by ≥5 points on the same questions, rerun the Mistral and Qwen3-8B cells at the larger budget before 4 Jan. Otherwise keep 128 and report the control. | Removes the strongest reviewer attack on two of three models: 41-46% of Reasoner outputs are cut off at 128 tokens. Without it, every Mistral and Qwen3-8B number is open to "your agents were truncated". |
| 2 | **b1_qwen3_8b**: content-matched cache vs text | about 3.5 h | None; it is a measurement. | Takes contribution 1 from 2 models to 3. Also says whether Qwen3-8B's +6.7 cache-over-text gap (Holm 0.0037, R-010) is format, as on the other two, or a real channel effect, which would be a new finding. |
| 3 | **Fan-in screen** `p2_fanin_merge_qwen25`: 7 merge strategies, n=100, Qwen2.5 | about 1.5 h | **Gate:** `merge_concat` must match `real` on every question, else stop (bug). **Go** if `merge_reencode` (or another strategy) beats `real` with Holm p<0.05 over the six strategies **and** is not worse than `real@text`. **Deadline:** result by about 12 Dec. | **Go:** contribution 3 becomes diagnosis plus fix; the confirmation (row 4) follows. **No-go:** fan-in stays a limitation, citing 2611.29107 and 2611.06397. Either way the paper says which explanation holds: recency (`merge_right_aligned` fixes it) or independent encoding (only re-reading fixes it). |
| 4 | **Fan-in confirmation** (only if row 3 is go): best strategy, n=300 on Qwen2.5 plus Mistral | about 4 h | Same rule as row 3, at n=300. | Turns a 100-question screen into a reportable result on two models. Mistral checks that the fix does not hurt where there was no gap (28.7 vs 30.7). |
| 5 | **Zero-key attention mass**: 3 models x {zeroed, masked}, n=20 each | unknown (eager attention; start with one condition, n=20) | None; a mechanism measurement. Expected: masked ≈ 0. Zeroed is large on Qwen2.5 and Mistral and small on Qwen3. | Gives contribution 2 a "why": architecture-dependent attention to zero keys (QK-norm hypothesis). It also explains the split Cheng et al. report without explanation. Without it, "mask, don't zero" is a correction with no mechanism. |
| 5b | **Controlled timing**: cache vs B1 text vs message text, the same 50 questions, arms interleaved per question, CUDA-synchronised, idle GPU, Qwen2.5 and Mistral | about 1 h. Script: `scripts/timing_control.py` (matrix-runner `c5e2c08`, CPU-tested, 5 tests) | None; a measurement. | Makes contribution 1 a latency result as well as a token result. R-011's latencies are not controlled (sequential arms, means far from medians), so without this run the paper claims tokens only. |
| 5c | **Qwen3-4B**: light tuning, then chain HotpotQA (core arms) | about 5 h | None. | Answers the reviewer point "only 7-8B models" directly. Moved up from row 8: this is the only model size change that fits on 24 GB. |
| 5d | **Reduced thinking cell**: Qwen3-8B, thinking on, n=100, arms real and none | about 4-5 h (thinking is about 6x the decode) | Report as is. | Answers the reviewer point "Qwen3 only in non-thinking mode" at a fifth of the full cell's cost (the full one is 29 h). Cell `think_lite_qwen3_8b_hotpot` (matrix-runner `8928e45`). |
| 6 | **chain_qwen3_8b_2wiki** | about 8.6 h | Only after row 1's decision (it may need the larger budget). | Second dataset for the third model. |
| 7 | **deleg2_qwen25_hotpot**: delegation v2, already built, n=100 | about 4.7 h | Keep delegation in the paper only if real beats none clearly. Otherwise move it to limitations. | Decides whether the paper keeps three topologies or reports two, plus a delegation limitation. The current delegation cell had no power. |
| 8 | Remaining tier-1 cells: chain_mistral_2wiki, Llama-3.1-8B (tuning first, gated) | 8-17 h | As GPU time allows. | Breadth. Useful, but the paper's claims stand without them. |
| 9 | ~~Second donor seed~~ **Already done** under the older protocol: Qwen2.5 hidden chain, wrong arm 19.6 / 19.6 / 20.7% over three seeds (`runs_reports/claims_table_verified.md` row 17). | 0 | Cite it, with the protocol note. | Not needed. |
| 1b | **512-token wrong vs none, Mistral** (`ctrl512_mistral_hotpot_audit`: none, wrong, n=100) | about 1.5 h | If wrong < none at 512 (as under the old protocol), the chain wrong-vs-none claim depends on the token budget. Report it as such, and treat "wrong ≈ none" as a 128-token result. | Resolves a conflict found on 6 Dec (R-012): on the same questions 0-99, Mistral's wrong vs none was 14.6 vs 23.6 under the old protocol (512 tokens) but 22.1 vs 22.1 under v2 (128 tokens). |
| 10 | Optional: **reasoning-only relay** confirmation under protocol v2, n=300 | about 3 h, plus harness wiring (`mask_region` exists in the pipeline; matrix arms do not) | Include only if reasoning-only ≥ full relay minus 3 points. | Older n=100 region runs show reasoning-only ≥ passages-only in all four settings (§3b). The reasoning segment is a fraction of the cache, so this would be a second efficiency result. |

Rows 1-5 are the core of the revision, about 11 h plus row 5. Rows 5b-5d answer specific reviewer points, about 11 h.
Rows 6-10 fill the remaining days.

### 3b. CPU-only work (no GPU; Claude can do it)

- **Inventory of the older runs: DONE 6 Dec.** The 58 folders in `LAKV_wt\audit_checks\results` are **not unlogged**,
  correcting an earlier statement here. They are verified in `runs_reports/claims_table_verified.md` and
  `claims_table_v5.md` (`exp/rlm-v2`), rows 17-59. All of them come from before protocol v2 (`exp/fanin-and-malformed`,
  16-20 Nov):
  - 512 tokens, older prompts;
  - no per-question prompt or seed logging (`logs/AUDIT_generated.md`).

  They are valid as **paired, within-run** comparisons, so cite them as supporting evidence with that protocol note.
  The main tables stay on v2. What they already cover:

  | Plan question | Existing evidence (older protocol, n=100 each) | Claims rows |
  |---|---|---|
  | Contribution 2: does masking remove zero damage, per architecture? | **Complete 3 models x 2 datasets.** pad10 unmasked → masked: Qwen2.5 HotpotQA 22 → 58, Qwen2.5 2Wiki 13 → 47, Mistral HotpotQA 4 → 49, Mistral 2Wiki 1 → 35, Qwen3 HotpotQA 63 → 63, Qwen3 2Wiki 52 → 53. | 29, 35, 42, 46, 47, 50 |
  | Second donor seed | Done: 19.6 / 19.6 / 20.7 | 17 |
  | Need curve (hide gold passages) | Qwen2.5 monotonic −3/+8/+18/+32 points; Mistral and Qwen3 in `v13_s4_*` | 21 |
  | Region (reasoning-only vs passages-only) | Qwen2.5 HotpotQA 56 vs 54, Mistral 51 vs 47, Qwen2.5 2Wiki 40 vs 31, Qwen3 HotpotQA 63 vs 58 | 41 |
  | Wrong vs none in the hidden chain | 6 cells | 17, 53-59 |

  **Consequences:**
  - Row 5 (attention mass) only has to supply the **mechanism**. The causal evidence for contribution 2 already
    exists in 6 settings.
  - Row 9 is not needed.
  - The old wrong-vs-none cells **conflict** with v2 for Mistral (R-012). Row 1b resolves it.
- **Efficiency table for every B1 cell** (R-011 done for two; add `b1_qwen25_2wiki` and `b1_qwen3_8b` when it runs).
- **Fan-in "which child holds the gold" table for every merge strategy**, after the screen. This shows whether a fix
  recovers child 0's questions without losing child 1's.
- **Holm-adjusted tables with both EM and F1** (`scripts/make_tables.py`).
- **The timing script for row 5b**, CPU-tested before any GPU run.
- **Written predictions before every new run**, as for rows 1 and 3 (`docs/PREDICTIONS_*`), so the reviewers can see
  the decision rules came first.

### Commands

**Row 1, 512-token control.** The cells exist (`exp/matrix-runner` commit `644c2bf`): real and message-style
real@text, the same first 100 test questions, every agent at 512 tokens.
```powershell
cd C:\Users\Student5\Projects\LAKV_wt\matrix-runner
& $py scripts\run_matrix.py --cell ctrl512_mistral_hotpot
& $py scripts\run_matrix.py --cell ctrl512_qwen3_8b_hotpot
& $py scripts\run_matrix.py --cell ctrl512_mistral_hotpot_audit     # row 1b: none and wrong at 512
```

**Row 5b** (idle GPU, nothing else running):
```powershell
& $py scripts\timing_control.py --model Qwen/Qwen2.5-7B-Instruct --n 50
& $py scripts\timing_control.py --model mistralai/Mistral-7B-Instruct-v0.3 --n 50
```

**Row 5c**, Qwen3-4B: tune first, then share the setting as for the other models, then run the cell:
```powershell
& $py search\search_optuna.py --model Qwen/Qwen3-4B --relay text  --mode light --inherit Qwen/Qwen2.5-7B-Instruct
& $py search\search_optuna.py --model Qwen/Qwen3-4B --relay cache --mode light --inherit Qwen/Qwen2.5-7B-Instruct
# then set text = cache in configs\frozen\Qwen3-4B.json (keep a .before_share.bak), as done for Mistral and Qwen3-8B
& $py scripts\run_matrix.py --cell chain_qwen3_4b_hotpot
```

**Row 5d:**
```powershell
& $py scripts\run_matrix.py --cell think_lite_qwen3_8b_hotpot
```

**Row 2:**
```powershell
cd C:\Users\Student5\Projects\LAKV_wt\matrix-runner
& $py scripts\run_matrix.py --cell b1_qwen3_8b
```

**Row 3:**
```powershell
cd C:\Users\Student5\Projects\LAKV_wt\paper2-fanin
& $py scripts\run_matrix.py --cell p2_fanin_merge_qwen25
```

**Row 3 result (7 Dec): GO** (RESULTS_LOG R-013).
- The gate passed: concat = real on 100/100 questions.
- `merge_right_aligned` 53 vs real 38, Holm 0.013, equal to text (53). It is a positions-only fix, with no extra
  tokens.
- `merge_reencode` also 53 (Holm 0.0089).

**Row 4** (cells ready, `paper2/fanin-merge` `bce5ce3`; Mistral's frozen file is copied in):
```powershell
cd C:\Users\Student5\Projects\LAKV_wt\paper2-fanin
python scripts\run_matrix.py --cell p2_fanin_merge_qwen25_n300
python scripts\run_matrix.py --cell p2_fanin_merge_mistral_n300
```
About 3 h each. Pre-registered:
- primary: right_aligned vs real on Qwen2.5, Holm over {right_aligned, reencode};
- Mistral: right_aligned no worse than real by more than 3 points.

**Row 5.** Six runs: three models x two conditions. Start with one and check the time:
```powershell
cd C:\Users\Student5\Projects\LAKV_wt\matrix-runner
& $py scripts\attention_mass.py --model Qwen/Qwen2.5-7B-Instruct --dataset hotpotqa --condition zeroed --pct 20 --n 20
& $py scripts\attention_mass.py --model Qwen/Qwen2.5-7B-Instruct --dataset hotpotqa --condition masked --pct 20 --n 20
```
Then repeat both commands with `--model mistralai/Mistral-7B-Instruct-v0.3` and with `--model Qwen/Qwen3-8B`.

**Row 6:**
```powershell
& $py scripts\run_matrix.py --cell chain_qwen3_8b_2wiki
```

**Row 7:**
```powershell
& $py scripts\run_matrix.py --cell deleg2_qwen25_hotpot
```

### Calendar

| Dates | Rows |
|---|---|
| 6-12 Dec | 1, 2, 3, 5, 5b. The fan-in go/no-go is decided by 12 Dec. CPU: run inventory, R-011 for every B1 cell. |
| 13-20 Dec | 4 (if go), 5c, 5d, 7 |
| 21-27 Dec | 6, 8, 9, 10 as time allows; reruns; reserve |
| 28 Dec-4 Jan | writing only, no new GPU jobs |

## 4. What we can claim, and what we cannot

Safe, replicated:
1. **A real relayed cache carries the question's information.** HotpotQA chain, real vs none: Qwen2.5 56.7 vs 18.3,
   Mistral 49.3 vs 21.7, Qwen3-8B 60.7 vs 20.3.
2. **Cache and text are tied when text carries the same material** (B1), with the same answers in about 96% of
   questions at 17-22x less receiver prefill (R-011). The gap against the message-style text baseline is mostly
   **missing evidence**: that arm carries only the sender's reasoning, not the passages. Do not call it "format".
3. **Chain: wrong ≈ none** on Qwen2.5 and Mistral (p=0.80, 0.81). On Qwen3-8B wrong is below none only as scored
   (p=0.021), not with limit hits counted as wrong (p=0.5). Report both views.
4. **Fan-in: a wrong cache is worse than none** on both models (p=0.0125, 0.0009).
5. **Fan-in on Qwen2.5 loses 13 points to text.** The same tokens as plain ids score 49.0, so the loss is in merging
   separate caches. Mistral shows no significant gap.

Do not claim:
- that cache beats text on accuracy;
- any speed benefit, which is not measured in these cells;
- anything from the old delegation cell except "no power";
- the long-context pilot (74 vs 50) as established.

Settled:
- Zeroed and random replace only the relayed cache, never the receiver's own prompt (`docs/AUDIT_ARM_REPLACEMENT.md`
  on `exp/rlm-v2`). Finding 17 applies only to the C2C script.
- On Qwen3-8B, zeroed = none (R-010).

Always say which view a number uses: as scored, or limit hits counted as wrong.

## 5. Related work the revision must discuss (found 2026-12-06)

| Paper | What it does | How we relate |
|---|---|---|
| Huang et al., "Encoding-Time Access in Multi-Agent Systems" (2611.29107) | Blocking cross-worker attention during encoding loses quality even with full evidence coverage. No fix proposed. | Our fan-in result is the same phenomenon with real sub-agents and generated reasoning; we test fixes. |
| Peng et al., "Where Should a KV-Cache Repair Budget Go?" (2611.06397) | RAG non-prefix reuse: attention favours the chunk just before the question; recomputing the target chunk moved last helps. | Our re-encode strategy is the multi-agent analogue. The repair target is the agents' conclusions. |
| Baquero & Brito, CanonicalMerge (2607.01308) | Merge functions for parallel agents; concatenation is "BagMerge". | Reviewers already flagged it. Our merge arms test merge choices against controls. |
| KITE (2610.08820) | Receiver-side layer selection. | Why receiver-aware layer selection was dropped. |
| Cheng et al. (2608.04893); Zhang & Emu (2607.26773) | Already flagged by reviewers. | Unchanged. |

## 6. Not for this paper

- **The relay gate (C1).** The per-question oracle choosing cache or text gains only +3.3 to +4.0 points (in-sample
  upper bound), and the kill criterion needs ≥3.
- **Receiver-aware layer selection.** See KITE above.
- **Thinking mode, the full long-context cell and deleg_mistral.** Too costly for the remaining time.

## 7. Hyperparameter tuning: what to say (Dr. Shylaja's question)

- Optuna, GridSampler, 14 combinations (2 templates x 7 token budgets), few-shot fixed at 0. HotpotQA dev split
  (100 questions, never test or donor questions), real arm only, once for text and once for cache.
- Flat grids for Mistral and Qwen3-8B. For Qwen2.5, 128 tokens is too short and 256-512 is a plateau.
- Bayesian (TPE) search was planned and not used: with 14 points the grid is exhaustive.
- Text and cache share one setting per model on purpose (disclosed). The originals are in
  `configs/frozen/*.before_share.bak`.

## 8. Housekeeping before 4 Jan

- Back up `results\matrix`, `configs\frozen` and `search\studies` (matrix-runner) and `results\matrix` (paper2-fanin).
  They are untracked in git.
- Push the audit branches and `paper2/fanin-merge`.
- Run `scripts/make_tables.py` for Holm-adjusted tables.
- Keep the Google Doc and RESULTS_LOG in step after every run.
