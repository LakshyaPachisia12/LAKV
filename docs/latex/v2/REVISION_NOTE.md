# Revision note for ARR resubmission of Submission 6698

<!-- Draft 19 Dec 2026. Every number below is in RESULTS_LOG (R-009, R-010, R-015, R-033, R-034, R-036, R-041, R-082,
     R-083, R-087, R-090, R-091, R-092, R-093) and in the paper. -->
<!-- R-089 (Mistral-7B GSM8K content-matched chain) finished 19 Dec and is logged as R-101; it is the ninth row of the content x channel table (no none arm, so it is not in the wrong-vs-none counts). -->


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
- This now runs on nine settings: three tuned models on two datasets, plus Llama-3.1-8B and Qwen2.5-14B on HotpotQA, plus Mistral-7B on GSM8K (cache 56.3, text 56.0, 90% CI [0.0, +1.0]; wrong 8.5 on both channels, 0 disagreeing questions; no none arm).
- A new table in §4 shows the full 2 × 2 for each setting.

**Result.**
- **Real content:**
  - Cache and text are equivalent on all nine settings (two one-sided tests, ±5-point margin).
  - Every 90% interval lies within ±2 points on the six tuned settings and on Mistral-7B GSM8K, and within [−1.3, +4.0] on the two new models.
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
