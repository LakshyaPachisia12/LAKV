# Revision note for ARR resubmission of Submission 6698

<!-- Draft 19 Dec 2026. Every number below is in RESULTS_LOG (R-009, R-010, R-015, R-033, R-034, R-036, R-041, R-082,
     R-083, R-087, R-090, R-091, R-092, R-093) and in the paper. -->
<!-- 22 Dec: R-100 to R-117 added in the last section. R-089 (Mistral-7B GSM8K content-matched chain) finished 19 Dec and is logged as R-101; it is the ninth row of the content x channel table (no none arm, so it is not in the wrong-vs-none counts). -->


We thank the area chair and the reviewers. The meta-review asked for two revisions and noted that, at rebuttal time, the
controls behind them had only been promised. **Both have now been run, at n = 300 per setting, and are reported in the paper.**
The withdrawn result that motivated them ("a wrong cache is worse than no cache") is removed, and the paper explains
where it came from.

## Revision 1: wrong cache vs no cache with unmodified, length-matched donors, and a description of donor handling

**What we did.**
- Every wrong-arm result now uses **unmodified** donors.
- A donor is the real cache of a held-out question (HotpotQA validation questions 300-399, never scored).
- It is eligible only if its length is within 5% of the real cache's length at the same hop.
- It is injected exactly as computed: no padding, truncation or re-positioning.
- We re-measured wrong vs no cache under this procedure on three tuned models (Qwen2.5-7B, Mistral-7B, Qwen3-8B) and two datasets (HotpotQA, 2WikiMultihopQA). Each comparison is paired on the same questions.
- For Llama-3.1-8B and Qwen2.5-14B we ran the no-cache arm on the same 300 questions; its real arm reproduces the content-matched cell's real arm exactly, so the comparison is paired.

**Donor handling** is a new paragraph in §3 ("Donor handling"). It states:
- where donors come from;
- the 5% eligibility rule, and that it is applied against the real arm's length at every hop;
- that donors are never edited;
- that in the content-matched cells one donor, drawn once per question and hop, is shared by the wrong-cache and wrong-text arms;
- how many questions have no eligible donor (3-16 of 300 per cell), and that these are excluded from both wrong arms.

We also checked the logs of every substitution. Each donor is between 0.950 and 1.050 times the real cache's length, on all five models.

**Result** (the content × channel table in §4, last column; exact match, wrong minus none, 95% CI):

| Setting | Wrong | None | Wrong − none |
|---|---|---|---|
| Qwen2.5-7B HotpotQA | 16.8 | 17.5 | −0.7 [−3.8, +2.4] |
| Qwen2.5-7B 2Wiki | 23.6 | 21.2 | +2.4 [−1.3, +6.4] |
| Mistral-7B HotpotQA | 20.4 | 21.1 | −0.7 [−3.5, +2.1] |
| Mistral-7B 2Wiki | 18.9 | 18.6 | +0.3 [−4.1, +4.8] |
| Qwen3-8B HotpotQA | 16.0 | 18.8 | −2.8 [−5.6, −0.3] |
| Qwen3-8B 2Wiki | 24.7 | 24.3 | +0.3 [−3.0, +3.7] |
| Llama-3.1-8B HotpotQA | 10.8 | 18.5 | −7.7 [−11.8, −3.5] |
| Qwen2.5-14B HotpotQA | 20.8 | 20.4 | +0.3 [−2.4, +3.1] |

- With unmodified donors, a wrong cache is never better than no cache. On six of the eight settings it is also not meaningfully worse (−0.7 to +2.4 points, every interval spanning zero).
- Two settings show a harm: Qwen3-8B on HotpotQA (−2.8) and Llama-3.1-8B (−7.7, p = 0.0005). In both, the same wrong content given as text costs as much (−3.5 and −7.0), and the two channels disagree on at most two questions. Misleading content can mislead the receiver, but the cache does not amplify it over text.
- This shared content harm is different from the two failures that are specific to KV relay, which §4 now separates from it:
  - zero-filled slots put the receiver below no relay (§5);
  - caches merged from three or more children fall behind the same tokens read as text (§6).
- The real cache beats no cache by 21-40 points on every setting.
- The earlier 23-30-point "wrong is worse than none" gap came from cutting or zero-padding donors to the target length. §5 now analyses why zero-padding is not neutral (zero keys draw attention on models without QK-norm), and no result in the paper uses that procedure.

## Revision 2: real and wrong content through the cache and through text, with the same donors

**What we did.**
- We added a content-matched text arm: the receiver re-reads, as ordinary input, exactly the token stream the cache holds.
- We crossed it with real and wrong content. Both wrong arms use the same donor.
- This now runs on eleven settings: three tuned models on two datasets, plus Llama-3.1-8B and Qwen2.5-14B on HotpotQA, plus Mistral-7B on GSM8K (cache 56.3, text 56.0, 90% CI [0.0, +1.0]; wrong 8.5 on both channels, 0 disagreeing questions; no none arm), plus Llama-3.1-8B on GSM8K (cache 83.7, text 84.7, 90% CI [−2.7, +0.7]; wrong 45.9 vs 47.6) and on MMLU-Pro (cache 50.0, text 48.7, 90% CI [−1.7, +4.3]; wrong 36.7 vs 35.3), both registered before the run and with no none arm (RESULTS_LOG R-113).
- A new table in §4 shows the full 2 × 2 for each setting.

**Result.**
- **Real content:**
  - Cache and text are equivalent on all eleven settings (two one-sided tests, ±5-point margin).
  - Every 90% interval lies within ±2 points on the six tuned settings and on Mistral-7B GSM8K, and within [−2.7, +4.3] on the four untuned settings.
- **Wrong content:**
  - The cache and text arms disagree on at most 2 of 285-297 questions in nine settings; on Llama-3.1-8B GSM8K and MMLU-Pro they disagree on 9 of 294 and 6 of 278 (2/7 and 5/1).
  - Real beats wrong by 12-47 points (12 on MMLU-Pro), by nearly the same amount through either channel. The two channels' gaps differ by at most 2.7 points.
- **Reading:** whatever the receiver gets from a relayed cache, right or wrong, it gets the same from the same tokens as text. Relaying a cache instead of text changes the cost: the receiver re-reads 13-22 times fewer tokens. It does not change what is communicated.
- The margin was fixed after four cells had run. The seven cells run after that are the confirmatory test, and all seven pass.
- On Llama-3.1-8B MMLU-Pro about 30% of questions have an agent that used all 512 tokens, in every arm alike (88-98 of 300); the paper's table says so.

## Other changes in this version

- **Two more models** (Llama-3.1-8B and Qwen2.5-14B):
  - They run the content-matched chain and the fan-in merge, both pre-registered.
  - They were run with one setting fixed before any run and were not tuned, so only within-model differences are interpreted.
  - This answers the concern that all models were 7-8B and mostly Qwen.
- **Fan-in (the fan-in table in §6):**
  - Concatenating separately built caches loses accuracy on four of five models; Mistral-7B shows no loss.
  - Right-aligning the children's positions, a training-free fix, recovers the loss on all four: fully on three, and most of it at 14B (52.0 vs text's 56.3). On Mistral it does no harm.
  - The fix adds 9.7 points on Llama-3.1-8B and 10.7 on Qwen2.5-14B (both p = 1e-4; Holm over the two models).
  - We applied the same content-matched control to fan-in with 2-4 children. It shows a limit of KV relay, and we report it as one. Right alignment equals joint re-reading of the same tokens at 2 children. At 4 children the jointly read tokens win by 10.8 points (Qwen2.5) and 13.5 points (Qwen3-8B), both p < 1e-4. So §6 now gives the rule: right-align caches for up to two children; beyond that, re-encode or relay text.
- **Zero-filled vs masked slots on the two new models (§5, pre-registered, n = 100):**
  - Zero-filling the last 10% of every relayed cache scores 1 (Llama-3.1-8B) and 7 (Qwen2.5-14B), 17-18 points below no cache.
  - Masking the same slots scores 53 and 65, within one point of the intact cache (54 and 66).
  - Masked beats zeroed by 52 and 58 points (Holm p < 1e-15). The zero-key effect now holds on five models up to 14B.
- **Systems cost (§4 and the appendix):**
  - In median wall time the cache is 0.9-1.0 s faster than the same content as text, and 0.7 s slower than message text.
  - We report medians only. A few long text hops slowed down when GPU memory spilled past the 24 GB card.
  - The relayed cache is 13,552-46,356 times larger in bytes than the same content as text (155-679 MB vs 10-16 KB per question). KV relay saves receiver prefill, not bandwidth, and the paper now says so.
- **Statistics:**
  - All comparisons are paired (exact McNemar, bootstrap intervals), with Holm correction within pre-declared families.
  - The paper no longer claims that every timeout-rate pair is significant. The reviewers correctly pointed out that zeroed vs random gives p = 0.50.

## Results added on 22 December (RESULTS_LOG R-100 to R-117)

All of these are in the paper source; the numbers are from the logs named in brackets. None of them changes a claim in Revisions 1 or 2.

- **What the cache carries (§4, Figure 1; R-103, R-105, R-109, R-114).**
  - We restricted what the sender may write (nothing, 8 to 64 tokens, uncapped, or a distractor sender) and gave the receiver the cache, the sender's message as text, or the sender's whole token stream as text.
  - The cache is flat at 56.5-58.5 (Qwen2.5-7B) and 56.5-58.0 (Llama-3.1-8B). The message-only text rises from 19.0 and 20.0 at cap 0 to 53.5 and 49.5 uncapped.
  - The full-text arm matches the cache within ±5 points in every cell where it was run (cap 0, distractor, uncapped; both models; every 90% interval inside ±5), and beats message-only text by 38-42 points at cap 0 and with the distractor sender.
  - Reading: the cache holds the sender's reading, and text that carries the same reading matches it. We do not claim the cache stores the passages verbatim, and we did not run full text at the caps between 0 and uncapped.
  - This reverses the first reading in R-103/R-105 ("the cache carries something text does not"), which was drawn against the wrong comparison.
  - The Llama distractor cache (63.5 against 57.0-58.0) has no Qwen2.5 counterpart and no mechanism; the paper reports it without a claim.
- **Fan-in with more children (§6, Figure 3; R-104, R-108).**
  - A decomposition at K = 2, 3, 4 (n = 200) on Qwen2.5-7B and Qwen3-8B. The same tokens read jointly beat the right-aligned merge by +8.0 and +12.0 at K = 4 and by nothing at K = 2.
  - The pre-registered agreement gate failed in bf16 (92.0-98.5% identical aggregator tokens against the 97% bar). The decomposition is therefore labelled exploratory.
  - An fp32 rerun of the 76 questions where the joint pass and the rebuilt cache disagreed found all 76 agree, so we read the gate failure as bf16 near-ties. This covers K = 4 on two models only, and the questions that agreed in bf16 were assumed to agree in fp32.
  - Hiding the first four slots recovers +2.0 points (intervals include 0). The factors are not additive: context and positions each have a different size depending on the order of the steps.
- **Zero-fill, mechanism (§5, Figure 2; R-100, R-102).**
  - OLMo-2-7B (QK-norm, untuned): intact 57, masked 54, zero-filled 56, no relay 19. Masked minus zero-filled is -2.0 [-9, +5]; equivalence at ±5 is not shown (90% CI [-8, +4]), a masking benefit of 10 points or more is excluded.
  - The 10% logit audit on three models orders where 0 falls among the real logits (99.4%, 74.3% and 57.7% of real keys below 0) in the same order as the damage. R-110 (Modal, n = 20) adds the other three models, so Figure 2b now has six: the zeroed tail takes 0.602 (Llama-3.1-8B), 0.384 (Qwen2.5-14B) and 0.087 (OLMo-2-7B) of the attention against 0.092, 0.144 and 0.145 with real content (6.5, 2.7 and 0.60 times). The pooled six-model Spearman is +0.89 (registered on three: +0.86); within OLMo-2 it is -0.39. The damping equation is within 0.05 on Qwen2.5-14B and OLMo-2 but **not on Llama** (predicts 0.681, measured 0.602), which the paper states.
  - We re-checked section 5 against the logs: all 15 rows of the attention table match the saved summaries, and the 0.99 / 0.93 correlations, the 6.5e-4 layer-0 gap and the Mann-Whitney p of 0.0003 reproduce. Two statements were corrected: Qwen3-8B's masked-versus-zeroed cells differ on up to two questions (not one), and Qwen3-8B's layer-dropping accuracy with masking is 61 against 63 with zeros (the draft said 63 against 63).
- **Which layers (§5, Figure 4a; R-115, updated by R-122 and R-126 on 23 December).**
  - Qwen2.5-7B, zero-filling 10% in one third of the layers: bottom 0.0, middle +2.0, top +20.0 points lost, against 40.0 for the whole cache. Half of the harm sits in the top third.
  - Swapping one third of the layers for a donor's gives drops of 17.0, 27.7 and 50.5, which sum to nearly three times the whole-cache drop (34.4) and put the top-third swap (5.4%) below no relay. That swap builds an inconsistent cache, so we do not read it as the location of the evidence, and the paper says so.
  - **Correction after the Llama and Mistral runs (R-122, R-126): the location is model-specific.** On Mistral-7B the bottom third loses +42.0 of +47.0 and on Llama-3.1-8B +52.0 of +53.0 (top third -1.0 and +2.0); the top-third result is Qwen2.5 only. The sentence "half of the harm sits in the top third and none in the other two" now says so and is not a general claim. Inside Qwen2.5's top third no three-layer slice costs more than 5 points (sum 3.0 against 20.0). Mistral's whole-cache numbers (52.0, 5.0) reproduce the dose grid exactly.
  - The Llama evidence swaps are distributed (34.7, 43.6, 24.5 against 41.1), with the same inconsistent-cache caveat.
- **Role inheritance (§4, Figure 4b; R-116).**
  - Only the sender received a system-prompt suffix (write in capitals / begin with a marker). On Qwen2.5-7B the Verifier follows the capitals instruction on 17.1% of questions through the cache and 1.0% through text (+16.1, p = 8e-9), and the marker on 13.0% against 1.5% (not pre-registered, because the sender itself always obeys the marker).
  - The final answer follows on at most 1%, and accuracy stays within 5 points. Reading the outputs, the cache's Verifier carries on in the sender's voice (it opens like the sender on 11.0% of standard questions through the cache against 2.0% through text), so we do not claim obedience to a system prompt as such.
  - Mistral-7B shows nothing, but its sender ignores the instruction.
  - **Added 23 December (R-123, R-124, R-125).** Hiding the sender's 30-32 suffix tokens from attention at the receiving hops (Qwen2.5-7B, n = 200) takes the Verifier from 17.1% and 13.0% to 0.0% and 0.0%, accuracy unchanged, and the sender-voice openings fall to the text level too: the instruction is read from its own tokens. The leak replicates on Llama-3.1-8B (caps +19.8 and marker +13.6, clean subsets of 101 and 59) and Qwen3-8B (caps +19.5 on 41 clean questions; all-200 numbers of 82.5% and 99.5% mostly measure voice-following because its sender obeys on 79.5% and 100%). "Rides on a copying tendency" is replaced. The mask was run on one model.
- **Depth and compounding quantization (Appendix; R-117).** On MuSiQue, accuracy is flat from 2 to 4 hops and the 4-bit cost is 4.0-6.5 points at every depth (+5.0, +6.5, +4.0). It does not grow with depth, but the pre-registered rule gives "inconclusive". Accuracy is near the floor (17-24%) and no no-cache arm was run.
- **Not yet in the paper:** nothing pending from the logs. The two dangling references (`fig:overview`, `fig:pareto`) were removed on 24 December (no such figures exist; the pareto sentence now points to Appendix~\ref{app:timing}). The paper has not been compiled on this machine (no LaTeX), so the layout of the four figures and of `tab:rules` is untested, and I could not render Fig 4's regenerated PDF to look at it.

## Checks added on 23 December

- `verify_exp3to6.py` did not match the model, so Qwen2.5 band rows replaced Mistral and Llama rows of the same question ids and every 32-layer band cell reported problems. Fixed; all 8 local and 10 Llama cells PASS. The result files were never affected.
- Mistral's real and whole-cache zero10 (52.0, 5.0) reproduce the earlier dose grid to the digit.

**24 December:** section 8 now has four rules (the fourth: a relayed cache is not private; hide sender-only instructions) and Table `tab:rules` (one row per topology: chain, fan-in K=2 and K=4, delegation, role on Qwen2.5 and Llama). Every cell is traced to its R-entry in the comment above the table. The Llama masked cells wait for R-127 (`\pending{R-127}` x 4). The chain row's text column is a different question set from its first two columns (stated in the caption).

**26 December (R-129, R-130; the last two runs, experiments now frozen):**
- **MuSiQue, cache against no cache (§4 robustness; R-130).** At two hops (Qwen2.5-7B, n = 200): cache 23.5%, text 19.5%, no cache 5.5%. Cache minus none +18.0 [+11.5, +24.5], 42 vs 6 questions, p = 1e-7; text minus none +14.0, p = 2e-5. The last `\pending` is gone.
- **Hiding the sender's suffix on Llama-3.1-8B (§4 role paragraph, §8 Rule 4, `tab:rules`, Fig 4b; R-129). This one weakens a sentence.** The marker leak goes from 13.6% to 0.0% (59 clean questions, Holm over four p = 0.023), but the capitals leak only halves, 19.8% to 9.9% (101 clean questions; M - C -9.9 [-17.8, -2.0], Holm over four p = 0.062; still 9.9 points above text, p = 0.008). The pre-registered reading rule gives "partial" for caps and "direct token leakage" for the marker. Masked accuracy is 54.5% against 57.0% for the plain cache.
- **What changed in the text:** "was run on one model" became "on two models, not on Qwen3-8B"; "the instruction is read from its own tokens" is now scoped to Qwen2.5-7B and the Llama marker; Rule 4 says hiding removed the leak in three of four settings and halved it in the fourth, and that text left at most 1.5% in all four; §9 no longer says the Llama replications are not run and states that the remaining caps leak is unlocated. Fig 4 caption and panel b now draw the Llama masked bars.
- **Holm.** The pre-registration says Holm over four tests; the analysis script applies it per suffix. R-129 reports the pre-registered one (caps M - C 0.062); the per-suffix value (0.031) would have passed, so the choice matters for one cell and the paper uses the stricter one.
- **Not done, by decision:** the mask arm on Qwen3-8B and the Mistral/Llama layer sub-bands. They stay as stated limitations.
