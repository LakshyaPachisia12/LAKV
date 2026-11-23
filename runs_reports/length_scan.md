FAN-IN (Qwen2.5-7B, HotpotQA, 2 children, strict 5%: donor length within [0.95, 1.05] x target, both children need a donor)
child cache length: target mean child0 1004, child1 975; min 388, max 2474; generated tokens mean 96
| held-out pool size (questions; 2 children each) | expected question skip rate (any child unmatched) | child0 miss | child1 miss |
|---|---|---|---|
| 50 | 12.3% | 7.6% | 5.7% |
| 75 | 9.3% | 6.1% | 4.2% |
| 100 | 6.4% | 3.4% | 3.9% |
| 150 | 5.8% | 2.7% | 3.6% |

RLM+KV DELEGATION (answer-region matching, strict 5%: donor answer length within 5% of the real child's answer length)
scored `kv` sessions n=50: 69 child calls, mean 39.1, median 37, p10/p90 16/69; calls per session: {0: 17, 1: 11, 2: 16, 3: 4, 7: 2}
fraction of calls with answer length <20 tokens (5% window = exact match only): 19%
| donor answer regions in pool | held-out sessions needed (at 1.38 calls/session) | per-call miss | per-session skip (any call unmatched; sessions with 0 calls never skip) |
|---|---|---|---|
| 50 | 36 | 11.4% | 13.5% |
| 75 | 54 | 5.0% | 7.5% |
| 100 | 72 | 2.1% | 3.5% |
| 150 | 109 | 1.1% | 1.8% |
