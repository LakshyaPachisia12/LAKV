# What the paper can claim now (2026-11-19)

Source: `claims_table_v4.md` (row numbers in brackets). Setup throughout: a three-agent chain passes its KV cache from one model call to the next; "dropped" means the receiver gets no cache; "real" means it gets the true cache; n = 100 questions per arm unless stated. Models: Qwen2.5-7B, Mistral-7B-v0.3 (Qwen3-8B in a few rows). Datasets: HotpotQA, and 2WikiMultihopQA for the newest rows. Nothing here has been run with more than one hide seed or more than one run per arm.

## 1. Strong (measured directly, tight or highly significant, no dependence on the discarded padded arm)

- **A real cache carries information.** Real relayed KV beats zeroed or random noise by a wide margin, on both Qwen and Mistral [7, 8].
- **Uniform int8 compression costs nothing measurable** (Qwen 56 vs 57%, Mistral 56 vs 56%; almost no discordant questions) [1]. int4 breaks because of a per-head quantization problem that per-channel keys fix [4]; the anchor offset correction fails badly [2].
- **A clean wrong cache of the right length is not harmful the way a padded one is.** In the hidden chain it equals having no cache; in the visible chain it equals the real cache [17, 18]. Replaying the same question's own cache is as good as real [19].
- **Zero-padding and zero-fill damage the answer because the receiver attends to the zero positions.** Accuracy falls steeply with dose [28]; hiding those positions with an attention mask restores padding to the real level, on Qwen and on Mistral [29, 30, 35]. The padding result also reproduced on the second dataset for both models (pad10 masked equals real) [46, 47, 50], but those 2Wiki rows are single runs and rated WEAK.

## 2. Qualified (say it with the stated limit)

- **Hiding passages from the receiver opens a real-vs-dropped gap.** On HotpotQA it grows with the number hidden (-3, +8, +18, +32 pp) [21]; on 2WikiMultihopQA it does not (+14, +8, +9, +21 pp) and is not a clean dose-response [48]. Safe wording: hiding *all* passages gives a large, significant gap on both datasets (+32 and +21 pp). Do not claim a smooth curve.
- **Masking fill15 recovers only part of the accuracy** in three of four model/dataset cells; padding recovers fully in all four [50, 46, 47]. A post-hoc grouping of four borderline cells, not a mechanism.
- **On 2Wiki the unmasked corrupted caches are worse than no cache at all** (Qwen -11 and -15 pp; Mistral -24 and -25 pp vs dropped) [46, 47]. On HotpotQA/Qwen they were not worse than dropped [28].
- **Region ablation:** hiding either the reasoning text or the passage text leaves accuracy about real, so neither alone is needed. Supports "redundant", not "this region carries the information" [41].
- **Fan-in with two wrong children** scores below no cache, by about 7 pp pooled over three donor draws (post-hoc pooling, CI just excludes 0); one wrong child is harmless [24, 36, 37, 38]. Do not cite the single-draw 11.6% as a point value [37].
- **Architecture dependence:** Mistral's layer selection collapses, Qwen's does not [3]; Qwen3-8B is unharmed by padding or fill even unmasked, and its attention on the zero positions is tiny (0.8-2% vs 42-46% on Qwen2.5, 5 questions) [12, 42, 43].
- Single agent about equals relay [6]; delegation with a wrong answer region behaves like real [25]; Mistral visible chain [20]; fan-in real vs dropped is borderline (p = 0.0501) [22].

## 3. Not claimable

- **"A wrong cache is worse than no cache" as a headline** and the ladder real > mismatched > zeroed/random: these rested on the old padded arm, which was shown to be a padding artifact [9, 10, 11, 13, 14, 23, 26, 27]. Only the narrow fan-in version in section 2 survives.
- **Which layers matter.** The layer-band run is confounded (dropped layers became attended zero positions) [40]; layer and mechanism questions stay open [33, 32].
- **Real accuracy is non-monotone in the number of hidden passages** (hiding everything beats hiding one or two gold passages on both datasets). This is an observation with an untested hypothesis, chosen post-hoc with uncorrected tests [49]. It can motivate a follow-up; it cannot be a result.
- **Any Mistral or 2Wiki dose-response.** Only two doses exist on Mistral and on 2Wiki [44, 47, 48].
- **Cross-architecture bridge (C2C), donors with right passages but wrong answer, fan-in mechanism, Mistral/Qwen3 fan-in or delegation controls:** unverified or never run [15, 16, 31, 32, 34].
- **Anything about mechanism for the fill15 or Qwen3 results**; the data are descriptive.

Status key in the table: SUPPORTED = measured and tight; WEAK = one seed, one model pair or borderline; SUPERSEDED = overturned; OPEN = not run or confounded. Rows 36-39, 48-50 contain post-hoc or pooled analyses and are flagged there.
