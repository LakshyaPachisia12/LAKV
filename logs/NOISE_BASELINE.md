# Noise baseline: how much two runs of the same condition differ, and how to read 1.05 vs 1.0 with it

Written 2026-11-27. Design only; nothing was run for this file. Numbers marked (est.) are estimates; "measured" names the file.

## 0. Why it is needed, and what is already known

Both the saved penalty-1.05 run and the penalty-1.0 rerun are **greedy** (`do_sample` is False, `lakv/pipeline.py:273`; see
`logs/RERUN_COMPARE.md`), so there is no sampling noise and no seed. Yet two greedy runs of a 3-hop free-running chain can still differ, because
a tiny numerical difference at one argmax can send a turn down another path, and later turns amplify it.

Evidence that this is not hypothetical, **measured** on files already saved: `logs/a1_noise_floor_20261126_111245` (Qwen2.5-7B, bf16, n=50, the text
chain, old stream) generated every question twice with the identical prompts and decoding, changing only the attention kernel (sdpa vs eager):
- parsed-answer agreement 32 of 50; raw-answer agreement 9 of 50;
- re-scored against gold (CPU, this turn): accuracy 22 vs 24 of 50, both correct 18, sdpa-only 4, eager-only 6: **10 of 50 questions (20 %) flip correctness
  between two runs that differ only in numerics**, exact McNemar p = 0.75 (the flips are symmetric).

So a large discordant count between two runs is **not** evidence of an effect by itself. What separates an effect from noise is asymmetry (b far from c) and,
for the penalty question, the capped-turn counts (`scripts/count_capped_hops.py`). The identical-rerun case is different: the chain was recorded as
bit-identical across reruns in earlier work (`docs/CLAUDE_LEGACY.md`, around line 367: the n=50 audit rerun reproduced accuracy and F1 exactly), whereas the RLM prototype
was *not* (15 of 50 text sessions differed until the determinism flags were added, same file, line 752). For the chain this has to be checked again on the
current code and hardware rather than assumed.

## 1. Three kinds of repeat, from cheapest and tightest to the most informative

| Repeat | Differs in | What it measures | Needs |
|---|---|---|---|
| **R, identical rerun** | nothing: same code, commit, settings, GPU | whether the pipeline is deterministic; if the discordance is 0, any difference between two *other* runs is caused by what differs between them, not by machine noise | nothing new: rerun the same command |
| **E, kernel perturbation** | attention implementation (sdpa vs eager) | the discordance caused by a numerics-only change: the size of "chaotic" divergence in this chain | a `--attn_implementation` option on `run.py` (the loader already has the parameter, `run.load_model(..., attn_implementation)`; the flag is missing). One small code change later; the A1 noise-floor script already switches kernels on one loaded model |
| **P, tiny penalty change** | `repetition_penalty` 1.05 vs 1.04 | the discordance caused by a decoding change too small to matter semantically: the *closest null for the 1.05 vs 1.0 question* | nothing new: `scripts/rep_penalty_rerun.py --repetition_penalty 1.04` |

R tells whether a rerun is a valid null at all. E and P give the null *rate of flips* a perturbation of this kind produces. P is the right yardstick for 1.05 vs
1.0 because it perturbs the very same mechanism by 1/5 of the amount; E shows how much of any discordance is plain numerics.

## 2. The cheap version (n=100) and the full version

Cell: Qwen2.5-7B, HotpotQA, hidden-passage chain `A_nopass`, v1 behaviour (no v2 switch), the same questions as the 1.05 reference (the first 100 of `results/v13_n300`,
which makes its 100 per-question outcomes directly usable as the "original" for R, E and P comparisons).

Arms: **real** (`A_nopass`) and **none** (`A_nopass_audit_dropped`) only. Neither needs a donor pool, so there is **no pool disk**; the wrong arm is left out here because its
donor draw is seeded and its pool costs 10.7 GB with option 1 (est.).

| Version | Runs | Arms x questions | GPU hours (est., 11 s per question per arm) | Disk |
|---|---|---|---|---|
| **Cheap** | R, P (E needs the small code change) | 2 runs x 2 arms x 100 | 4 x 100 x 11 s = **1.2 h** | results folders, tens of MB; no pool |
| Cheap + E | R, E, P | 3 runs x 2 arms x 100 | **1.8 h** | same |
| Full | R, E, P at n=300 | 3 x 2 x 300 | **5.5 h** | same |
| Wrong arm added (R only) | one rerun of `wrong` at n=300 | 300 x 11 s + pool pre-pass 0.3 h | **1.2 h** | a pool, 10.7 GB with `--pool_hop2_only` (est.), deleted after |

Order: **R first** (0.6 h for two arms at n=100). If R shows zero discordant questions, the 1.0 rerun can be compared with the 1.05 run directly and every
difference is attributable to the penalty (plus the wrong arm's donors); if R shows discordance, every comparison between runs needs the noise rate. Then P (0.6 h), then E.

Commands (for the user, from a frozen worktree; nothing was run):
```
python scripts/rep_penalty_rerun.py --model Qwen/Qwen2.5-7B-Instruct --dataset hotpotqa --n 100 --repetition_penalty 1.05 --arms real none --output_dir results/noise_R --device cuda --profile_path profiles/qwen_gsm8k.json
python scripts/rep_penalty_rerun.py --model Qwen/Qwen2.5-7B-Instruct --dataset hotpotqa --n 100 --repetition_penalty 1.04 --arms real none --output_dir results/noise_P --device cuda --profile_path profiles/qwen_gsm8k.json
```
(R sets 1.05 explicitly, which is the preset's own value, so it repeats the 1.05 reference's setting; the saved reference used `run.py` without this script, so the first
check is that R reproduces the reference's first 100 answers: that is a free determinism check of the *old versus current* code too.)

## 3. How it is used to read the 1.05 vs 1.0 comparison

Let `d(X, Y)` be the share of paired questions on which correctness differs between runs X and Y (discordant pairs over paired n), `b`, `c` the two discordant counts.
Take the noise rates from the repeats on the same questions: `d_R`, `d_P`, `d_E`.

1. **Is the comparison even interpretable?** If `d_R = 0` (bit-identical rerun), the machine adds no noise and the 1.05-vs-1.0 differences come from the penalty and the wrong arm's donors.
   If `d_R > 0`, report `d_R` next to every between-run comparison and never read a discordant count smaller than it as an effect.
2. **Size of the difference.** Compare `d(1.05, 1.0)` with `d_P` and `d_E`. Because chaotic divergence gives a large `d` for *any* perturbation (about 20 % at n=50 for sdpa vs eager in the
   text relay, measured above), a 1.05-vs-1.0 discordance of that size says only that the runs are different samples of the same process.
3. **The signal is the asymmetry, not the size.** Noise flips are symmetric (b about c; the measured pair had 4 vs 6). The penalty effect, if any, shows as `b` different from `c`
   (exact McNemar, as `compare_runs.py` prints) and as a change in accuracy by arm. To judge an observed `(b, c)`, compare its asymmetry `b - c` with that of `P` and `E`
   (the same statistic under a null perturbation): an observed asymmetry outside the range the repeats show is an effect; inside it is noise.
4. **Mechanism check.** Penalty 1.0 can bring repetition loops back; the capped-turn counts (`logs/RERUN_COMPARE.md`, section 2) say whether accuracy moved because turns ran to the cap.
   A change with zero new capped turns and symmetric flips is noise; with many capped turns it is truncation.
5. **Per arm.** Do this for real and none separately; the none arm has no cache and may be more (or less) sensitive. Do not pool arms to reach a bigger n.
6. **Reporting.** State the repeats used, `n`, `d_R`, `d_P`, `d_E`, and the observed `(b, c)` in the same table as the penalty comparison. Say plainly that n=100 repeats estimate `d` with about +/-8 points
   (binomial, 95 %, at d = 20 %), so a cheap-version baseline can only exclude a large noise rate, not measure a small one.

## 4. Where else the baseline matters

- **B1** (`logs/B1_DESIGN.md`): real text vs real cache on the same content differ by numerics (A1: answer agreement 0.92 at 7B bf16); read the interaction contrast against `d_E`.
- **B5** (`logs/B5_DESIGN.md`): the fan-in pipeline's reproducibility is undocumented; run R on 20 questions first.
- **Any v2 pilot against its v1 reference** (`logs/V2_PILOT_PLAN.md`): the old-vs-new differences include noise; the same repeats apply.

## 5. What this does not do

It does not prove determinism for other models or topologies, does not replace the capped-turn count, and does not turn a symmetric discordance into an effect or the reverse.
It measures one noise rate on one cell. If the 1.0 rerun is run on another GPU or software versions than the reference, R must be run in that environment too.
