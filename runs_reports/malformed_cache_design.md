# Dose-response of malformed caches (design only, nothing implemented)

Written 2026-11-16. No code written or run for this document. **[estimate]** marks numbers that are not measured.

## 0. Question

Is the old `mismatched` arm's extra harm (7.0% vs dropped 20.0% with passages hidden; 29% vs 59% with passages visible) produced by the **malformed shape** of the cache (tail zero-padding or truncation), by the **wrong content**, or by an interaction? Stage 3.1/3.2 and the three donor seeds already show a clean length-matched wrong cache sits at the dropped level (about 19.6–20.7% hidden, 55.4% visible). This experiment asks the reverse: **how much corruption of a cache does it take to push accuracy below "no cache", and which kind of corruption does it?**

Setting for the first pass: Qwen2.5-7B-Instruct, HotpotQA, chain with passages hidden (`A_nopass`), n=100, same idx as the saved baseline `results/run_20261011_122408` (real 52.0%, dropped 20.0%, old padded mismatched 7.0%). Greedy decoding gives bit-reproducible real and dropped arms, so these two are **reused, not rerun**, after a 20-question regression.

## 1. Corruption operators

Applied to a relayed cache of length `L` positions (every layer's K and V together), on **both** relayed hops, as in the other audits. Strength `p in {10%, 25%, 50%}`; `m = round(p * L)` positions (for `pad`, see its row: zeros are `p` of the final cache).

| Operator | What it does | Length after | Cache content |
|---|---|---|---|
| `trunc` (tail truncation) | remove the last `m` positions | `L - m` | content missing, nothing added |
| `pad` (tail zero-pad) | append `m` zero positions (K=V=0) after the real positions, with `m = round(p*L/(1-p))` so that the zero positions are a fraction `p` of the FINAL cache (same definition the old arm's pad fraction has) | `L + m` | all real content, plus zero positions |
| `fill` (in-place zero-fill) | set the **last** `m` positions of K and V to zero, same length | `L` | last `m` positions zeroed |

- `fillhead` (added after calibration, 25% and 50% only): zero the **first** `m` positions (the prompt and passages part), same length. Localises where the answer information sits.
- "Tail" is the generated reasoning at the end of the hop, which with passages hidden is the main route to the answer. An optional `fillhead` (zero the **first** `m` positions: the passages and prompt) is listed in section 8 for localisation.
- The receiver's new tokens continue at `position = new cache length` in all three, as the chain already does for the old padded arm (position ids come from the injected cache length).
- Zero K gives attention logit 0 (not minus infinity), zero V adds nothing to the output but still takes softmax mass. That is the untested mechanism hypothesis for why padding hurts more than "absent". `trunc` vs `fill` at equal `p` isolates exactly that (absent vs present-as-zero); `pad` vs `fill` isolates the added zeros from the lost real content.
- Each operator at 100% equals roughly the existing `zeroed` arm (`fill`) or an empty cache (`trunc`), and at 0% equals real. Both are used as end-point checks.

## 2. Two targets

1. **real**: operator applied to the REAL cache. Shows how much corruption real content tolerates.
2. **lm**: operator applied to a clean **length-matched wrong** cache (donor within 5%, unmodified). Shows whether wrong content plus the operator reproduces the old padded arm.

Length-matching happens first, then the operator, so strength is a fraction of the target's own length and the donor's content is the only difference between the two targets.

## 3. Config names

`A_nopass_audit_<target>_<op><pct>`, target in `real|lm`, op in `trunc|pad|fill`, pct in `10|25|50`.
Examples: `A_nopass_audit_real_pad25`, `A_nopass_audit_lm_trunc50`.
That is 3 ops x 3 strengths x 2 targets = **18 new arms**. Reused references: `A_nopass`, `A_nopass_audit_dropped`, `A_nopass_audit_mismatched` (saved), `A_nopass_audit_length_matched` (three donor seeds, saved; non-skipped subset). New parser entries live in `AUDIT_MODE_SUFFIXES` in `lakv/evaluator.py` and a dispatch branch in `lakv/causal_audit.py`; the `lm` target also needs the length-matched pool (about 20 GB for A_nopass, rebuilt, about 15 min).

## 4. Per-sample logging

Per hop: operator, strength, `L_before`, `L_after`, modified position range `[start, end)`, max/mean |K| and |V| of the modified region before and after, donor question key and donor length (lm), pad/truncate positions (must equal `m`), receiver start position id. Per sample: predicted and raw answer, correct, F1, generated token count and `hit_token_cap`, garbage flag (the repetition/CJK signature scan used throughout the project), per-hop latency, skipped/skip reason (lm only). Run-level: a hash of each hop's post-operator cache for a determinism check. Plus 0% sanity arm on a handful of questions: operator at 0% must reproduce real bit-identically.

## 5. Statistics

- Exact paired McNemar (`lakv.stats.mcnemar_test`) per arm vs **dropped** and vs **real**, same idx, non-skipped subset for lm arms (full-n numbers reported alongside, skips counted wrong, as in stage 3).
- Family: the 9 real-target arms x 2 references = 18 tests per pass; report raw p and Holm-adjusted p. **Primary (pre-registered)**: `real_*50` vs real (3 tests) and `lm_*50` vs length-matched (3 tests); everything else exploratory.
- Dose-response: for each operator and target, regress correctness on strength `s in {0 (real), 10, 25, 50}` (0 = saved real arm, same questions). Report the linear-probability slope per 10 percentage points of cache and a **paired bootstrap over questions** (10,000 resamples, 95% CI), and the strength at which the fitted line crosses the dropped level (20%). Also report the monotonicity count (how many of 3 consecutive steps decline).
- Power: with 100 pairs, a difference is detectable at p<0.05 only if about 15 or more points separate the arms (for example 15 vs 5 discordant pairs). Smaller steps (10% vs 25%) will not be individually significant; the slope test is the powered one.
- Always check raw text before trusting a number (garbage rate, token cap), as for every other run in this project.

## 6. Pre-registered outcomes and what each would mean

Reference accuracies: real 52.0, dropped 20.0, old padded mismatched 7.0, length-matched about 19.6–20.7 (hidden Qwen2.5, n=100).

| # | Observation (at p=25–50%, n=100) | Reading |
|---|---|---|
| H1 | `real_pad` stays within about 10 points of real (about 42%+) at 25%, falls toward dropped by 50% | tail zeros alone are not very toxic; the old padded arm's 12-point-below-dropped harm needs something else |
| H1b | `real_pad` falls **below dropped (<20%)** at 25% or less | zero positions by themselves are toxic: padding alone explains much of the old mismatched effect |
| H2 | `real_trunc` declines monotonically to about the dropped level, not below it | pure content loss behaves like absence: a shorter cache is just less information |
| H2b | `real_trunc` falls **below dropped** | a truncated cache is misleading, not just missing |
| H3 | `real_fill` is lower than `real_trunc` at equal strength (gap of 10 or more points, p<0.05) | zero vectors actively harm beyond lost content (consistent with the zero-K/softmax mass hypothesis) |
| H3b | `real_fill` is about equal to `real_trunc` | no zero-specific harm; length change vs zeros does not matter |
| H4 | `lm_pad` / `lm_fill` at 25–50% drop to about 7–12% (near the old padded arm) | **the old padded arm's extra harm is reproduced by the operator on a wrong cache**: the padding artifact is the explanation for "worse than none" |
| H4b | `lm_*` stays at about 19.6% (dropped level) at every strength | wrong content under any of these operators does not go below none; the old arm's harm needs the actual pad/trunc size distribution or the interaction of donor length and position, which this design under-samples |
| H5 | `real_*` at 50% falls **below** `lm_*` at 50% | real content with tail damage can be worse than a clean wrong donor: malformed beats wrong in harm |
| H6 | non-monotone dose-response (for example 25% worse than 50%) | operator is interacting with something length-specific (position ids, hop-2 prompt shape); do not read the slope, investigate |

Anything that contradicts a prior in a way I cannot explain from the raw text gets reported as unexplained, not rounded into a story.

Calibration of strength: the old arm's real pad/truncate amounts were never logged (only a boolean). `scripts/analyze_mismatched_padding.py` on `exp/matched-donor` estimates them from existing data; it has not been run. **It should be run first (CPU, minutes)** so that 10/25/50% can be compared with the typical fraction the old arm modified.


## 6b. Calibration against the old mismatched arm (CPU analysis, 2026-11-17)

Source: `padding_distribution.md` / `padding_analysis.md` in `LAKV_runs\`, from the saved v9 runs (Qwen2.5 `run_20261009_113254`, `_150444`, `_184238`; Mistral `_141020`, `_234807`, `_093630`; Qwen3 `_221317`). **Target lengths are exact** (from stored cache bytes, divisible in 200/200 cases). **Donor lengths are estimates**: exact donor prompt length plus the median generated length (the result files do not store the donor's length). Fraction modified = |donor - target| / target.

Pooled over runs, point estimate (hop 1 / hop 2):

| model | <10% | 10-25% | 25-50% | >50% | median | p90 |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | 29% / 33% | 34% / 31% | 28% / 27% | 9% / 9% | 17.6% / 17.3% | 48.6% / 47.2% |
| Mistral-7B | 28% / 33% | 34% / 31% | 27% / 26% | 10% / 10% | 19.0% / 17.1% | 50.7% / 49.9% |
| Qwen3-8B | 25% / 37% | 35% / 34% | 28% / 22% | 12% / 7% | 20.4% / 14.1% | 52.2% / 45.6% |

Reading:
- About half of substitutions were padded and half truncated (50:50 to 61:39 by run, estimate). The old arm therefore combined both operators.
- Typical modification was about 15-20% of the target; about 30% of substitutions were under 10%, about 30% between 10 and 25%, about 27% between 25 and 50%, and about 9-10% above 50%. The p90 is about 50%. The sensitivity range over plausible donor generated lengths shifts the share at or above 25% by roughly +-10 points (for example 27-52% for the first Qwen row).
- **Conclusion: the design levels 10/25/50% cover the old arm's range** (10% is the lower third, 25% the upper-middle, 50% about the 90th percentile). The old arm was NOT mostly outside them, so the dose levels are **unchanged**. Only about 9-10% of old substitutions were above 50%, which the design does not reach; a 75% arm is optional and not worth the GPU time in the first pass.
- Because the median is about 17-20%, a 15% or 20% arm would match the typical old substitution better than 25%. Not added: 25% already sits within one bin of it, and the slope test uses all levels. Say if you want it.
- Note the old arm modified *whichever hop it was applied to* by these fractions at both hops, which is why the design applies each operator to both relayed hops.

## 7. GPU time and phasing (first pass kept under 3 hours)

Measured per-question times (hidden chain, Qwen2.5, stage 3.2): `A_nopass` 9.1 s, length-matched 7.8 s, i.e. about 13–15 min per n=100 arm. Corrupted caches may produce long garbage that runs to the token cap (latency inflates several-fold on Mistral zeroed/random arms; not measured on Qwen hidden), so I budget about 17 min per arm **[estimate]**.

| Pass | Arms | Time [estimate] |
|---|---|---|
| Pre-check (CPU) | padding-size analysis, unit tests of operators, 0% bit-identity on 5 questions | under 30 min |
| **Pass 1 (target < 3 h)** | the **9 real-target arms** (`real_{trunc,pad,fill}{10,25,50}`) **plus `real_fillhead25` and `real_fillhead50`** (11 arms, decision 2026-11-17), n=100, plus regression of `A_nopass` on 20 questions | 11 x about 13-17 min = about 2.4-3.1 h [estimate]; the upper end exceeds 3 h, so run `fill`/`fillhead` last and stop early if needed |
| Pass 2 | rebuild lm_nopass pool (about 15 min) + the **9 lm-target arms** | about 2.5–3 h |

Pass 1 alone answers H1–H3 and the slope for real content. H4/H4b (the part that bears on the paper's headline claim) is Pass 2. If you want H4 in a single pass, use n=50 for all 18 arms (about 2.3 h) at the cost of power. An obvious saving (not implemented): the Reasoner hop is identical in every arm, and caching its output would cut about a third of each arm's time but needs code changes.

## 8. Risks

1. **Strength is ambiguous.** A percentage of cache length is not a percentage of information: with passages hidden the tail is the reasoning text, the head is the passages. Tail operators remove the most task-relevant part first. Add the optional `fillhead` (zero the first `m`) if you want content-region localisation; not in the first pass.
2. **Compounding across hops.** The operator runs on both relayed hops and hop 2's input already carries hop-1 damage in the Verifier's text. A hop-specific variant (corrupt only hop 1 or only hop 2) would separate them; not in the first pass.
3. **Padding makes later positions shift** (`pad`) or shortens (`trunc`) the cache the receiver's tokens continue from; a position-only effect is confounded with content loss. The `real_pad` vs `real_fill` contrast separates these (fill keeps positions).
4. **Token-cap garbage** inflates latency and may turn "wrong" into "cut off" answers; report the garbage rate with every arm.
5. **Multiple comparisons** (18 tests per pass). Primary tests are pre-specified; the rest are labelled exploratory.
6. **The old padded arm's size distribution** is unknown (only a boolean logged), so a dose that matches it cannot be chosen from the logs. The CPU analysis in section 6 addresses this.
7. **Single model, topology and task.** Same scope limits as the length-matched results: Qwen2.5, chain, HotpotQA.
8. **Implementation risk**: new operators touch `causal_audit.py` and the evaluator suffix table on the matched-donor branch. They need CPU unit tests (shape, modified range exact, the rest unchanged, 0% identity) before any GPU time is spent.
9. **Disk**: the lm pass needs the 20 GB pool plus space for results; 60 GB free is enough once the Mistral pool is deleted.
