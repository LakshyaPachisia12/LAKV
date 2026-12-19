# Revision note for ARR resubmission of Submission 6698

<!-- Draft 19 Dec 2026. Fill the two [R-083] placeholders when the none arms for Llama-3.1-8B and Qwen2.5-14B finish.
     Every number below is in RESULTS_LOG (R-009, R-010, R-015, R-033, R-034, R-036, R-041, R-082) and in the paper. -->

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
- For Llama-3.1-8B and Qwen2.5-14B the wrong arm is in the paper. Their no-cache arm is [R-083].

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
| Llama-3.1-8B HotpotQA | 10.8 | [R-083] | [R-083] |
| Qwen2.5-14B HotpotQA | 20.8 | [R-083] | [R-083] |

- With unmodified donors, a wrong cache is no better than no cache. It is also not meaningfully worse: five of the six settings are within −0.7 to +2.4 points.
- The one exception is Qwen3-8B on HotpotQA (−2.8 points). The same wrong content given as text is −3.5 there, so the cache does not amplify the harm.
- The real cache beats no cache by 21-40 points on every setting.
- The earlier 23-30-point "wrong is worse than none" gap came from cutting or zero-padding donors to the target length. §5 now analyses why zero-padding is not neutral (zero keys draw attention on models without QK-norm), and no result in the paper uses that procedure.

## Revision 2: real and wrong content through the cache and through text, with the same donors

**What we did.**
- We added a content-matched text arm: the receiver re-reads, as ordinary input, exactly the token stream the cache holds.
- We crossed it with real and wrong content. Both wrong arms use the same donor.
- This now runs on eight settings: three tuned models on two datasets, plus Llama-3.1-8B and Qwen2.5-14B on HotpotQA.
- A new table in §4 shows the full 2 × 2 for each setting.

**Result.**
- **Real content:**
  - Cache and text are equivalent on all eight settings (two one-sided tests, ±5-point margin).
  - Every 90% interval lies within ±2 points on the six tuned settings, and within [−1.3, +4.0] on the two new models.
- **Wrong content:**
  - The cache and text arms disagree on at most 2 of 285-297 questions in any setting.
  - Real beats wrong by 20-46 points, by nearly the same amount through either channel. The two channels' gaps differ by at most 2.7 points.
- **Reading:** whatever the receiver gets from a relayed cache, right or wrong, it gets the same from the same tokens as text. Relaying a cache instead of text changes the cost: the receiver re-reads 13-22 times fewer tokens. It does not change what is communicated.
- The margin was fixed after four cells had run. The four cells run after that are the confirmatory test, and all four pass.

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
- **Statistics:**
  - All comparisons are paired (exact McNemar, bootstrap intervals), with Holm correction within pre-declared families.
  - The paper no longer claims that every timeout-rate pair is significant. The reviewers correctly pointed out that zeroed vs random gives p = 0.50.
