# A1 follow-up rules (pre-declared)

Declared 2026-11-26, after the first A1 gate result (`logs/a1_20261126_103113`: GATE FAILED under
the frozen rule, answer agreement 0.92 < 0.95; every other criterion passed) and before any
follow-up was run or any follow-up script was written. The frozen A1 thresholds are not changed.

1. **The original A1 result stays reported as FAILED under the frozen rule.**

2. **fp32 test (Qwen2.5-3B, float32).** If answer agreement >= 0.98 and decisive top-1 agreement
   >= 0.999, the relay mechanics are exact, and the 7B bf16 gap is numerical.

3. **Noise floor test (7B bf16, text arm with sdpa vs text arm with eager attention).** If
   relay-vs-text answer agreement is within 2 questions of text-vs-text agreement, the 7B gap is at
   the noise floor.

4. **First-divergence margin.** If at least 80% of the questions whose answers differ first
   diverge at a position where the text arm's top-1 minus top-2 logit gap is below 0.5, the
   divergence is a near-tie flip.

5. **If none of these hold,** treat it as a possible relay bug and investigate the splice boundary
   positions.

6. **These follow-ups were added after the first gate result.** Say so in any report.

---

## Additional rules, declared 2026-11-26 after the margin run (`logs/a1_divergence_*`)

The margin run showed 3 of 7 divergences were near-ties, so rule 4 above was not met, and questions
13, 23 and 44 have large top-1 gaps in both arms for different tokens. Rules 1-6 and every
threshold above are unchanged. These rules are added after seeing that result, and before any new
script was written or run. Say so in any report.

7. **Token identity rule.** For every question and hop, the token ids the cache arm holds in the
   relayed cache must equal the token ids the text arm receives as input. Any mismatch means the two
   arms compared different contexts, and the A1 result must be re-evaluated after fixing it.

8. **Same-prefix logit rule.** At the first divergence step of questions 13, 19, 22, 23, 30 and 44,
   compute next-token logits three ways on the identical prefix:
   (a) text arm, incremental decode as generated;
   (b) text arm, one full forward pass over the prefix;
   (c) cache arm, one full forward pass from the relayed cache.
   - If (a) and (b) differ by more than 2 logits in the top-2 gap or in the top-1 choice, the
     divergence is decode-versus-prefill numerical sensitivity.
   - If (a) and (b) agree but (c) differs by more than 2 logits, the relay changes the distribution
     beyond rounding, and the fp32 result decides what it means.

9. **idx 43 rule.** If the cache arm's step recorder omits the stop token, report this as a
   bookkeeping artifact, and report the near-tie fraction both with and without idx 43. Rule 4
   stays at 80%.
