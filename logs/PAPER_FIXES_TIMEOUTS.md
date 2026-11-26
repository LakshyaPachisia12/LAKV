# Paper fixes: timeouts and RLM delegation results (proposals only)

`docs/latex/main_v9.tex` is **not edited** here. Each entry gives the line number(s) in the
current file, the current sentence, whether the re-computed numbers support it, and a proposed
replacement. Numbers in the proposals are copied from generated files, never computed by hand:

- `logs/TIMEOUT_AUDIT.md`: per-arm timeouts, accuracy two ways, and (last section) the
  timeout-rate McNemar family with Holm correction.
- `logs/RLM_EXTRA_PAIRS.md`: none vs the two wrong arms.

Data: RLM+KV ladder `results/rlm_kv_check/run_20260916_203322` (bit-identical rerun
`run_20260918_113108`); none from `run_20261010_120819`; length-matched wrong from
`LAKV_runs/sendback/s3_rlm_lm.tgz`, 48 of the first 50 questions. "Mismatched" in the paper is
the **old padded** wrong arm.

## The claim "every timeout-rate pair is significant"

It appears twice (lines 499-501 and 1030-1032). It is **false** for:

- **zeroed vs random**: b=0, c=2, p=0.50 (Holm 1.0). Not significant, uncorrected or corrected.
- **real vs mismatched (old padded)**: p=0.0309 uncorrected, but **Holm p=0.1235**. Not
  significant after Holm correction over the 8-test family.

It holds after Holm for real vs zeroed, real vs random, mismatched vs zeroed and mismatched vs
random. The claim never covered the no-cache or length-matched arms. Neither differs from real in
timeout rate (none vs real p=0.2188, Holm 0.6562; length-matched vs real p=0.5078, Holm 1.0).

## Locations

| # | Line(s) | Section | Current sentence (abridged where long) | Supported? | Proposed replacement |
|---|---|---|---|---|---|
| 1 | 497-501 | 5, Model-driven delegation | "Whether a session finishes within its turn budget tracks the same ordering and resolves the leg accuracy cannot: the share of sessions that time out is 22% for real, 42% for mismatched, 72% for zeroed and 76% for random, with every pairwise difference significant, including mismatched vs. random (p<0.0001; Appendix~\ref{app:behavioral})." | **partly**: the four rates are right; "every pairwise difference significant" is false | "Whether a session finishes within its turn budget follows the same ordering: 22% of real sessions time out, 42% with the padded mismatched cache, 72% zeroed and 76% random. After Holm correction over eight timeout comparisons, zeroed and random each time out more often than real and than mismatched (Holm p≤0.0003). Real vs. mismatched (p=0.031, Holm 0.12) and zeroed vs. random (b=0, c=2, p=0.50) are not significant. Neither the no-cache arm (14%) nor a length-matched wrong cache (29%, 48 questions) differs from real (Holm p≥0.66)." |
| 2 | 489-491 | 5, Model-driven delegation | "The audit still resolves: kv beats zeroed (p=0.0078), random (p=0.0039) and mismatched (p=0.0156), with F1 differences of +0.210, +0.230 and +0.167 (all CIs exclude zero)." | **partly**: the three p-values are right with timeouts counted as wrong; F1 differences not rechecked here. With timed-out questions excluded, real and zeroed/random agree on every question both finished (b=c=0) | "...kv beats zeroed (p=0.0078), random (p=0.0039) and padded mismatched (p=0.0156) when timeouts count as wrong. The gap is carried by timeouts: on questions where both sessions finish, real and zeroed or random give the same answers (no discordant pairs), and real vs. mismatched is 1 vs. 0 (p=1.0)." |
| 3 | 492-494 | 5, Model-driven delegation | "Zeroed and random land at 8.0% and 6.0% rather than near zero because the root's direct path to the passages bypasses the audited channel, so this audit is narrower than the other two." | **yes** for the numbers (8.0, 6.0); the mechanism is not tested by this audit | Keep the numbers. Change "because" to "plausibly because", or cite the delegated-and-completed analysis as the evidence. |
| 4 | 494-497 | 5, Model-driven delegation | "The dropped control here is directionally consistent but not significant (kv vs. dropped p=0.22; dropped vs. mismatched p=0.25, 3 of 3 discordant pairs favor dropped)." | **partly**: both p-values and the 3-of-3 are right, but "mismatched" is the padded arm. With a length-matched wrong cache, the direction reverses | "The dropped control is not significant (kv vs. dropped p=0.22). Dropped beats the padded mismatched cache 3 of 3 discordant pairs (p=0.25), but a length-matched wrong cache scores 22.9% vs. dropped 16.7% (1 vs. 4 discordant, p=0.38, 48 questions), so there is no wrong-below-none effect here once padding is removed." |
| 5 | 589-591 | 6, Conclusion | "The wrong-below-none result is ... directional but not significant in the delegation loop." | **no**: it is directional only for the padded arm; the length-matched arm points the other way (see #4) | "In the delegation loop no wrong-below-none effect is detected: with length-matched donors the wrong cache scores slightly above no cache (not significant)." (The chain and fan-in parts of this sentence also depend on the padded arm; see logs/AUDIT.md. Not covered here.) |
| 6 | 745-749 | Table `tab:ladder` caption | "Real beats zeroed and random at p<0.0001 in every row except Qwen3-8B and the delegation loop, where a direct path to the passages keeps zeroed and random above zero." | **yes** (the delegation row's p-values are 0.0078 and 0.0039, so the exception is right) | Keep, and add: "In the delegation row, the zeroed and random deficits come from timeouts (Appendix~\ref{app:behavioral})." |
| 7 | 766 | Table `tab:ladder`, delegation row | `24.0/32.3 & 8.0/11.2 & 6.0/9.2 & 10.0/15.5 & 0.0156` | **partly**: accuracies and p are right (F1 not rechecked); the Mismatched column is the padded arm | Label the column (or footnote the row) "padded donor", and add a length-matched entry from the same 48 questions: real 22.9 vs length-matched 22.9 (b=2, c=2, p=1.0). |
| 8 | 1027-1029 | App. `app:behavioral` | "Timeout rate, mean turn count, and mean delegation-call count are monotonic across conditions (real 22% timeout, 7.72 turns, 1.38 calls; mismatched 42%/8.48/1.12; zeroed 72%/9.46/0.76; random 76%/9.60/0.66)." | **partly**: the timeout rates are right; turn and call counts were not rechecked in this audit | Keep the timeout rates, add none 14% and length-matched 29% (48 q), and say "monotonic across the four substitution conditions" (none and length-matched do not fit the ordering). Recheck the turn and call counts before keeping them. |
| 9 | 1030-1035 | App. `app:behavioral` | "Substituting 'session finished without exhausting its turn budget' for 'correct' in the same paired McNemar test, every comparison is significant, including mismatched versus random (p<0.0001), exactly the leg final-answer accuracy left unresolved (real vs. mismatched p=0.0309; real vs. zeroed/random p<0.0001 each; mismatched vs. zeroed p=0.0001)." | **partly**: each quoted p-value is right uncorrected (mismatched vs. zeroed is 6.1e-5, so "p<0.0001" is more accurate than "p=0.0001"), but "every comparison is significant" is false (zeroed vs. random p=0.50), and real vs. mismatched does not survive Holm | "On the finished/timed-out indicator (exact McNemar, Holm over eight comparisons): real vs. zeroed Holm p=2.9e-6, real vs. random 1.2e-7, mismatched vs. zeroed 0.0003, mismatched vs. random 9.2e-5. Real vs. mismatched (p=0.031, Holm 0.12) and zeroed vs. random (b=0, c=2, p=0.50, Holm 1.0) are not significant, and neither are none or length-matched vs. real. All discordant counts are in Table X." |
| 10 | 1054-1057 | App. `app:nondeterminism` | "...exact match, F1, timeout rate, and delegation-call count are bit-identical across both runs (0 of 250 raw answers differ)." | **partly**: exact match and timeouts reproduce on every question of every channel (checked); F1, call counts and raw answers not rechecked in this audit | Keep. Optionally cite `logs/TIMEOUT_AUDIT.md` ("rerun reproduces EM and timeouts: True"). |
| 11 | 1004-1005 | App., Reproducibility | "Greedy decoding is bit-identical across reruns ... in the delegation loop after our determinism fix" | **yes** for EM and timeouts (see #10) | Keep. |
| 12 | 556-562 | 6, When the real cache matters | "The delegation loop, where the root keeps its own path to the passages, shows the weakest effects, as this account predicts." | **yes** (qualitative; consistent with #2 and #4) | Keep. Optionally add "and the wrong-cache effect there disappears with length-matched donors". |
| 13 | 31 | Abstract | No timeout or RLM number. The general claim "A wrong cache can be worse than silence" is not supported by the delegation data (see #4 and #5) | **not directly affected** by the timeout numbers | Covered by the title/abstract rewrite already planned (CLAUDE.md). |

Lines checked and not listed (descriptions of the setup, no result claims): 74, 95-97, 158,
182, 282-283, 897-901.
