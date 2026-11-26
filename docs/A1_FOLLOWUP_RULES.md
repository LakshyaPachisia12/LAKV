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
