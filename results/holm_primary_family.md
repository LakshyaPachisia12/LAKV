# Holm-adjusted primary family (8 comparisons)

b = questions only the FIRST-named arm answered correctly, c = only the second. Exact two-sided McNemar (lakv/stats.py), Holm over 8 tests.

| comparison | n_pairs | b | c | p_unadjusted | p_holm | paper_p_unadjusted | paper_p_holm | ratio_vs_paper | flag |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5 fan-in real vs mismatched | 100 | 30 | 1 | 2.98e-08 | 2.38e-07 | 3e-08 | 2.4e-07 | 1.01 |  |
| Qwen2.5 chain  dropped vs mismatched | 100 | 32 | 2 | 6.94e-08 | 4.86e-07 | 6.9e-08 | 4.8e-07 | 1.01 |  |
| Mistral chain  real vs mismatched | 100 | 30 | 3 | 1.4e-06 | 8.41e-06 | 1.4e-06 | 8.4e-06 | 1.00 |  |
| Qwen2.5 chain  real vs mismatched | 100 | 34 | 7 | 2.53e-05 | 0.000127 | 2.5e-05 | 0.00013 | 1.01 |  |
| Qwen2.5 fan-in dropped vs mismatched | 100 | 18 | 1 | 7.63e-05 | 0.000305 | 7.6e-05 | 0.0003 | 1.00 |  |
| Mistral chain  dropped vs mismatched | 100 | 30 | 7 | 0.000191 | 0.000573 | 0.00019 | 0.00057 | 1.01 |  |
| Qwen3-8B chain real vs mismatched | 100 | 14 | 13 | 1 | 1 | 1 | 1 | 1.00 |  |
| Qwen3-8B chain dropped vs mismatched | 100 | 3 | 3 | 1 | 1 | 1 | 1 | 1.00 |  |

Run files (relative to the results root):

- Qwen2.5 fan-in real vs mismatched: `recursive_poc_check/run_20261009_125426/transcripts.json`
- Qwen2.5 chain  dropped vs mismatched: `run_20261009_113254/experiment_results.json`
- Mistral chain  real vs mismatched: `run_20261011_141020/experiment_results.json`
- Qwen2.5 chain  real vs mismatched: `run_20261009_113254/experiment_results.json`
- Qwen2.5 fan-in dropped vs mismatched: `recursive_poc_check/run_20261009_125426/transcripts.json`
- Mistral chain  dropped vs mismatched: `run_20261011_141020/experiment_results.json`
- Qwen3-8B chain real vs mismatched: `run_20261011_221317/experiment_results.json`
- Qwen3-8B chain dropped vs mismatched: `run_20261011_221317/experiment_results.json`

Comparison with the paper: all unadjusted p-values within a factor of 1.5.
