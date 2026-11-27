# v2 pilot plan: n=100 chain pilots and the RLM pilot

Written 2026-11-27, updated the same day. Nothing here has been run, and **none of it runs before the penalty-1.0 rerun has reported its
capped-hop count** (the v2 pilots wait for it). **Estimates are marked "(est.)"**; measured figures say where they come from.
Commands are for the user to run, from a frozen worktree of the commit that carries these switches (the same rule as
`logs/GPU_RUN_PLAN.md`, item 8):

```
git worktree add ../LAKV_wt/gpu-v2pilot <commit>
cd ../LAKV_wt/gpu-v2pilot
```

Do not run any of this in `gpu-rerun`, `gpu-a1v2` or `gpu-a1v3`.

## 0. What `--protocol v2` turns on today

D3 (stop token relayed, no second BOS), D1 (penalty scope, hop 0 and receivers), D4 (neutral prompts, also for the text
relay), D2 (filler arms allowed), D11 (seeded random arm), D9 report (`d9_report.json`), and now also D7 (the text relay's
penalty, budget, scope and stop token; no text arm is in these chain pilots), D10 and D5 (RLM only: they have no effect on `run.py`). The penalty stays at the preset's
1.05: `run.py` has no penalty flag, so a penalty-1.0 pilot is not available through this command (the 1.0 rerun uses
`scripts/rep_penalty_rerun.py`, on v1 code). Per `docs/PROTOCOL_V2.md`, section 6, whether v2 uses 1.0 is decided after that
rerun reports its capped-hop count.

Every decision of the protocol table is implemented. A chain run with `--protocol v2` prints `protocol switches on:` with ten entries
(including `rlm_cue=none`); the RLM-only ones do nothing there.

Arms and their configs (chain, hidden-passage setting):

| Arm | Config |
|---|---|
| real | `A_nopass` |
| wrong (length-matched) | `A_nopass_audit_length_matched` |
| none | `A_nopass_audit_dropped` |
| filler a / filler b | `A_nopass_audit_filler_a` / `A_nopass_audit_filler_b` |
| zeroed | `A_nopass_audit_zeroed` |
| random | `A_nopass_audit_random` |

Order inside `--configs` matters twice: `A_nopass` must come first (the filler arms read its cache lengths), and putting
`A_nopass_audit_length_matched` second means `--delete_pool_after_cell` frees the pool after two arms instead of seven (the
pool is built before any arm starts, then only the wrong arm reads it).

## 1. Order

1. **Pool prefix check** (about 1 minute, about 1 GB, deleted by the script). Do this before any pilot:
   `scripts/check_pool_prefix.py` proves on the real model that `--pool_hop2_only` stores the same donors. If it prints FAIL,
   drop `--pool_hop2_only` from every command below (pool sizes then double, section 3).
2. **Smoke test** of the chain command: `--n_samples 5 --length_matched_pool_size 10`, a different `--donor_pool_dir` and
   `--output_dir`. About 8 minutes (est.: 5 questions x 7 arms x 11 s + 10 pool chains x 11 s). Check: `protocol switches on`
   lists six switches; `d9_report.json`, `skipped_questions.json` and the pool's `fingerprint.json` exist; the filler arms'
   `relay_cache_lens` equal the real arm's; capped-hop counts (`d3_capped_hops` in each cell summary) are small; the pool is
   deleted at the end.
3. **Pilot A: Qwen2.5-7B HotpotQA** (disk fits, best reference).
4. **Pilot B: Mistral-7B 2Wiki**, only after pilot A's pool is gone (its pool is 19 GB with option 1 and the drive has about
   27 GB free; the two never coexist).
5. **Pilot C: RLM, n=50** (three cue variants), last. **Nothing in this plan runs before the penalty-1.0 rerun has reported its capped-hop count.**

## 2. Chain pilots: commands

Pilot A (Qwen2.5-7B, HotpotQA, n=100):

```
python run.py --mode experiment --model Qwen/Qwen2.5-7B-Instruct --dataset hotpotqa --n_samples 100 --protocol v2 --greedy --configs A_nopass A_nopass_audit_length_matched A_nopass_audit_dropped A_nopass_audit_filler_a A_nopass_audit_filler_b A_nopass_audit_zeroed A_nopass_audit_random --length_matched_pool_size 100 --audit_donor_seed 0 --donor_pool_dir C:/Users/Student5/Projects/LAKV_runs/pools/v2_q25_hotpotqa --pool_hop2_only --delete_pool_after_cell --profile_path profiles/qwen_gsm8k.json --output_dir results/v2_pilot/q25_hotpotqa --device cuda
```

Pilot B (Mistral-7B-Instruct-v0.3, 2Wiki, n=100):

```
python run.py --mode experiment --model mistralai/Mistral-7B-Instruct-v0.3 --dataset 2wikimultihopqa --n_samples 100 --protocol v2 --greedy --configs A_nopass A_nopass_audit_length_matched A_nopass_audit_dropped A_nopass_audit_filler_a A_nopass_audit_filler_b A_nopass_audit_zeroed A_nopass_audit_random --length_matched_pool_size 100 --audit_donor_seed 0 --donor_pool_dir C:/Users/Student5/Projects/LAKV_runs/pools/v2_mistral_2wiki --pool_hop2_only --delete_pool_after_cell --profile_path profiles/qwen_gsm8k.json --output_dir results/v2_pilot/mistral_2wiki --device cuda
```

Smoke test (the same, shrunk): add `--n_samples 5 --length_matched_pool_size 10`, replace `--donor_pool_dir` by `.../pools/v2_smoke` and
`--output_dir` by `results/v2_pilot/smoke`.

Resume after an interruption: the same command plus `--resume_dir results/v2_pilot/<cell>/run_<timestamp>`. The pool is kept
if the wrong arm had not completed; it is reused only if its fingerprint matches (same switches, same slice). A pool this
run reused is never deleted, so if the first attempt died before the wrong arm finished, delete the pool by hand after the
resumed run (or accept the 10 to 19 GB until then). A pool built before `fingerprint.json` existed (for example the one
`gpu-rerun` uses) is refused unless `--accept_unfingerprinted_pool`; do not point these pilots at it.

### Time (est.)

The smoke timing is about 11 s per question per arm. The saved n=100 cells ran at 7 to 10 s per arm
(`results/matched_nopass_lm/run_20261116_132500` 9.1 and 7.8 s; `results/v12_2wiki_mistral/run_20261119_071913` 9.6 and 8.8 s),
so 11 s is a little conservative.

| Piece | Arithmetic | Hours (est.) |
|---|---|---|
| 7 arms | 100 questions x 7 arms x 11 s | 2.14 |
| pool pre-pass | 100 chains x 11 s | 0.31 |
| **one chain pilot** | sum | **2.44** |
| with 15% for slow questions and model loading (as in `logs/GPU_RUN_PLAN.md`) | x 1.15 | 2.8 |
| if zeroed and random run 4x slower (garbage output to the token cap; Mistral 43 to 45 s vs 9 to 19 s, CLAUDE.md finding 19) | 100 x (5 x 11 + 2 x 44) s + pre-pass, x 1.15 | up to 4.9 |
| both chain pilots | 2 x 2.44 | 4.9 base, up to 9.8 |
| smoke test | 5 x 7 x 11 s + 10 x 11 s | 0.14 (8 min) |

### Disk (est., with `--pool_hop2_only`; from `logs/POOL_DISK_OPTIONS.md`)

| Pilot | Pool of 100 chains | With option 1 | Free after (of the 27 GB free on 2026-11-26) |
|---|---|---|---|
| A: Qwen2.5-7B HotpotQA | 20.5 GB | 10.7 GB | about 16 GB |
| B: Mistral-7B 2Wiki | 36.6 GB | 19.2 GB | about 8 GB |

Without option 1 pilot B (36.6 GB) does not fit. Results folders are tens of MB. The pool is deleted when the wrong arm is saved
(`--delete_pool_after_cell`), so the peak lasts for the pre-pass plus the first two arms.

### Which pilots can share a pool

A pool is valid only for the same model, dataset, penalty, prompts, D3/D1/D4 switches, tokenizer, dtype, number of donors and held-out
slice (`fingerprint.json`). So:

- **A and B cannot share** (model and dataset differ), nor can either share with the n=300 cells (their held-out slice starts at
  question 300, not 100) or with a v1 run (D3, D1 and D4 change the cached tokens).
- **Reruns of the same pilot can share**: adding arms later, or running with `--no-fix_d2`, `--no-fix_d11` or `--no-report_d9`, does not change the
  fingerprint. To keep the option open, leave out `--delete_pool_after_cell` and delete the pool by hand when done.
- Within one run, all arms already share one pool (only the wrong arm reads it).

## 3. Comparing with the old pilots

The old cells keep their arms in different run directories, so each comparison is one command per source. `<new>` is the run
folder `run.py` creates under `--output_dir` (`results/v2_pilot/<cell>/run_<timestamp>`). The old runs are v1 (penalty 1.05, old
stream, original prompts), so differences mix D1, D3, D4 and the new arms' content; read them as "old pilot vs v2 pilot",
not as one switch. `compare_runs.py` pairs by question index, exact McNemar, and prints discordant counts.

Pilot A (Qwen2.5-7B HotpotQA n=100; manifest `configs/headline_cells.json`):

```
python scripts/compare_runs.py results/matched_nopass_lm/run_20261116_132500 <new> --arms real wrong
python scripts/compare_runs.py results/run_20261011_122408 <new> --arms none
```

Pilot B (Mistral-7B 2Wiki n=100):

```
python scripts/compare_runs.py results/v12_2wiki_mistral/run_20261119_071913 <new> --arms real none
python scripts/compare_runs.py results/v13_1d_mistral_2wiki/run_20261119_130821 <new> --arms wrong
```

The filler, zeroed and random arms have no old counterpart in these cells, so there is nothing to compare them with; compare
them with the new real, none and wrong arms in the same run with `lakv.stats`
(`python -m lakv.stats <new>/experiment_results.json A_nopass A_nopass_audit_filler_a A_nopass A_nopass_audit_dropped ...`, config names in pairs).
`<new>/d9_report.json` has real vs none on the full set and the matched subset.

## 4. RLM pilot (n=50): the three cue variants

Status 2026-11-27: D5, D7 and D10 are implemented, so the RLM script takes `--protocol` and the pilot below can be written as
v2 commands. **Nothing here runs until the penalty-1.0 rerun has reported its capped-hop count** (decision of 2026-11-27: the
v2 pilots wait for it). No v1 RLM pilot is planned.

`scripts/rlm_repl_kv_check.py --protocol v2` means: the cue off (`--rlm_cue none`, D5), `llm_query` returns a placeholder in
the kv channels (D10), and the D3/D1/D4/D2/D11/D9 switches, which this script does not read. The text channel is flagged as D6 in
the saved file. The pilot runs the cue three ways, one run each, same questions, same channels:

```
python scripts/rlm_repl_kv_check.py --model_name Qwen/Qwen2.5-7B-Instruct --n 50 --protocol v2 --channels kv kv_audit_length_matched kv_audit_dropped kv_audit_zeroed kv_audit_random kv_audit_mismatched text --length_matched_pool_size 100 --max_pool_sessions 150 --audit_donor_seed 0 --donor_pool_dir C:/Users/Student5/Projects/LAKV_runs/pools/v2_rlm_q25 --output_dir results/v2_pilot/rlm_q25_cue_none
python scripts/rlm_repl_kv_check.py ...the same... --protocol v2 --rlm_cue legacy --output_dir results/v2_pilot/rlm_q25_cue_legacy
python scripts/rlm_repl_kv_check.py ...the same... --protocol v2 --rlm_cue neutral --output_dir results/v2_pilot/rlm_q25_cue_neutral
```

(Write each command out in full when running; the second and third differ from the first only in `--rlm_cue` and `--output_dir`.
The answer-region pool depends on the cue variant, because the pool sessions run under the same cue, so the three runs must not share
a `--donor_pool_dir`: use `v2_rlm_q25_none`, `_legacy`, `_neutral`. With `--rlm_cue neutral` do not add `--no_kv_decision_cue`; it is refused.)

- **Arms.** real = `kv`, none = `kv_audit_dropped`, wrong = `kv_audit_length_matched`, zeroed, random, mismatched, and the text channel
  (D6: differs by design). There is no filler arm in the RLM script (D2 is a chain arm).
- **Timeout rate.** Every run saves `n_timeouts` and `timeout_rate` per channel (a session that ran out of turns without answering,
  counted as wrong), and `compare_runs.py` prints them.
- **Time (est.; one measured figure).** The only saved RLM run with timings (`results/rlm_kv_check`, n=50, text and kv) has a mean of
  9.6 s per text session and 11.4 s per kv session. At about 11 s: 7 channels x 50 sessions = 350 sessions = 1.1 h, plus up to 150 pool
  sessions = 0.5 h, plus 20 held-out sessions for `kv_audit_mismatched` = 0.06 h; **about 1.7 h per cue variant, 5.1 h for the three**
  (est.; the audit arms that never answer run to the turn limit and may be slower).
- **Disk (est.).** 100 answer regions x 1.95 MB (measured: 41 MB / 21 entries) = about 0.2 GB per variant. Negligible.
  `--pool_hop2_only` and `--delete_pool_after_cell` do not apply to this script.
- **Compare with the old runs** (`scripts/compare_runs.py` reads the RLM `transcripts.json` itself; `--layout auto` picks it). The old
  runs have the legacy cue on and no D10, so these are "old pilot vs v2 pilot" comparisons, not single-switch ones. `<new>` is the
  run folder the script creates under `--output_dir` (`.../run_<timestamp>`):

```
python scripts/compare_runs.py results/rlm_kv_check/run_20260918_113108 <new> --arms real zeroed random mismatched text
python scripts/compare_runs.py results/rlm_kv_check/run_20261010_120819 <new> --arms none
```

  The first old run has kv, zeroed, random, mismatched and text (n=50, the same questions); the second has `kv_audit_dropped`. No saved
  run has `kv_audit_length_matched`, so the wrong arm has no old reference. The cue variants compare with each other the same way:

```
python scripts/compare_runs.py <none run> <legacy run> --arms real none wrong zeroed random mismatched text
python scripts/compare_runs.py <none run> <neutral run> --arms real none wrong zeroed random mismatched text
```

  Each line also shows `timeouts old a/n, new b/n` for every channel. `compare_runs.py` pairs by question index and uses the exact
  McNemar test on exact match; a timeout counts as wrong.

## 5. What to look at before reading any accuracy

1. `protocol switches on:` in the log lists `fix_d3, fix_d1_hop0, fix_d1_receivers, fix_d4, fix_d2, fix_d11, report_d9`.
2. `d3_capped_hops / d3_relayed_hops` in each cell summary (capped hops get a stop token appended; if many do, the 512-token budget
   is too small and this decides the penalty question of `docs/PROTOCOL_V2.md`, section 6).
3. `skipped_questions.json` and `d9_report.json`: how many questions the wrong and filler arms lost, and real vs none on the full set.
4. Raw `raw_answer` text of zeroed, random and filler arms for garbage signatures, as in every earlier audit.
