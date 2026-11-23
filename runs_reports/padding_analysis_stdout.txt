# Mismatched-audit padding analysis (existing data, CPU only)

EXACT = computed from stored bytes/flags. EST = depends on the donor's generated length, which no result file stores (bounds and a median-based estimate are given).

- Qwen2.5-7B run_20261009_113254 (primary): n=100, bytes/position=57344, cache lengths integer-divisible: 200/200; scored-question generated tokens hop0 median 140.0 (p5-p95 70-278), hop1 median 156.0 (p5-p95 58-511).
- Qwen2.5-7B run_20261011_150444 (donor draw): n=100, bytes/position=57344, cache lengths integer-divisible: 200/200; scored-question generated tokens hop0 median 140.0 (p5-p95 70-278), hop1 median 178.0 (p5-p95 66-511).
- Qwen2.5-7B run_20261011_184238 (donor draw): n=100, bytes/position=57344, cache lengths integer-divisible: 200/200; scored-question generated tokens hop0 median 140.0 (p5-p95 70-278), hop1 median 152.0 (p5-p95 65-511).
- Mistral-7B-v0.3 run_20261011_141020 (primary): n=100, bytes/position=131072, cache lengths integer-divisible: 200/200; scored-question generated tokens hop0 median 91.0 (p5-p95 44-204), hop1 median 102.0 (p5-p95 43-511).
- Mistral-7B-v0.3 run_20261011_234807 (donor draw): n=100, bytes/position=131072, cache lengths integer-divisible: 200/200; scored-question generated tokens hop0 median 91.0 (p5-p95 44-204), hop1 median 88.5 (p5-p95 37-511).
- Mistral-7B-v0.3 run_20261012_093630 (donor draw): n=100, bytes/position=131072, cache lengths integer-divisible: 200/200; scored-question generated tokens hop0 median 91.0 (p5-p95 44-204), hop1 median 94.5 (p5-p95 36-511).
- Qwen3-8B run_20261011_221317 (primary): n=100, bytes/position=147456, cache lengths integer-divisible: 200/200; scored-question generated tokens hop0 median 116.5 (p5-p95 67-260), hop1 median 148.5 (p5-p95 82-281).

| run | kind | model | agent_idx | resized (EXACT) | target len mean (EXACT) | donor len mean (EST) | certainly padded | certainly truncated | padded (EST) | truncated (EST) | padded (plausible p5-95) | truncated (plausible) | pad fraction EST [lo,hi] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20261009_113254 | primary | Qwen2.5-7B | 1 | 100% | 1696 | 1675 | 24% | 38% | 50% | 50% | 40% | 47% | 9.8% [6.6%, 11.8%] |
| 20261009_113254 | primary | Qwen2.5-7B | 2 | 100% | 3427 | 3292 | 22% | 29% | 53% | 47% | 28% | 34% | 9.5% [4.8%, 12.2%] |
| 20261011_150444 | donor draw | Qwen2.5-7B | 1 | 100% | 1696 | 1580 | 24% | 32% | 61% | 39% | 48% | 35% | 12.3% [8.3%, 14.8%] |
| 20261011_150444 | donor draw | Qwen2.5-7B | 2 | 100% | 3451 | 3210 | 28% | 29% | 54% | 46% | 37% | 34% | 11.6% [6.2%, 14.5%] |
| 20261011_184238 | donor draw | Qwen2.5-7B | 1 | 100% | 1696 | 1642 | 18% | 31% | 49% | 51% | 39% | 40% | 9.6% [6.4%, 11.7%] |
| 20261011_184238 | donor draw | Qwen2.5-7B | 2 | 100% | 3427 | 3228 | 29% | 30% | 57% | 43% | 34% | 34% | 11.4% [5.8%, 14.0%] |
| 20261011_141020 | primary | Mistral-7B-v0.3 | 1 | 100% | 1816 | 1785 | 22% | 42% | 51% | 49% | 44% | 45% | 10.3% [7.6%, 11.5%] |
| 20261011_141020 | primary | Mistral-7B-v0.3 | 2 | 100% | 3642 | 3493 | 21% | 34% | 57% | 43% | 25% | 36% | 9.6% [4.8%, 11.3%] |
| 20261011_234807 | donor draw | Mistral-7B-v0.3 | 1 | 100% | 1816 | 1681 | 24% | 37% | 60% | 40% | 56% | 39% | 12.9% [9.6%, 14.3%] |
| 20261011_234807 | donor draw | Mistral-7B-v0.3 | 2 | 100% | 3633 | 3365 | 21% | 34% | 60% | 40% | 33% | 35% | 11.6% [5.7%, 13.2%] |
| 20261012_093630 | donor draw | Mistral-7B-v0.3 | 1 | 100% | 1816 | 1754 | 20% | 40% | 54% | 46% | 43% | 45% | 10.0% [7.4%, 11.3%] |
| 20261012_093630 | donor draw | Mistral-7B-v0.3 | 2 | 100% | 3641 | 3425 | 27% | 37% | 57% | 43% | 35% | 38% | 11.6% [5.9%, 13.1%] |
| 20261011_221317 | primary | Qwen3-8B | 1 | 100% | 1679 | 1656 | 23% | 41% | 51% | 49% | 38% | 45% | 10.1% [6.7%, 11.5%] |
| 20261011_221317 | primary | Qwen3-8B | 2 | 100% | 3373 | 3269 | 19% | 29% | 53% | 47% | 37% | 39% | 9.1% [5.9%, 10.8%] |
