import re
src = open('claims_table.md', encoding='utf-8').read().split('\n')
V = {  # row -> (verification text, optional replacements dict)
 1: "RECOMPUTED. CHANGED: Mistral is n=50 (not 100), run_20260907_130646 (32 layers -> Mistral), 28/50 vs 28/50, 0 discordant. Qwen run_20260907_141517 n=100 56 vs 57%, p=1 (1/2 discordant).",
 2: "RECOMPUTED. CHANGED: run_20260907_141517 D 50% vs E 9% p=1e-11 (42/1); vs E_int8 1% p=3.6e-15; old run_20260904_123559 D 44 vs E 12 p=4.4e-7 (37/5). CLAUDE.md's 'p~3e-5' does NOT match the saved files (far smaller).",
 3: "RECOMPUTED. CHANGED: Qwen run_20260907_141517 n=100 56 vs 50% p=0.345 (17/11); Mistral run_20260907_130646 n=50 56 vs 22% p=7.6e-5 (18/1), F1 63.3 vs 32.8 = -30.5; Qwen3 run_20260909_143518 n=50 54 vs 56% p=1.0 (1/2). Models verified by layer count (28/32/36).",
 4: "RECOMPUTED. run_20260907_201157 B_int4_kivi 52/100, F1 64.1; B_int4 0/100 in run_20260907_141517. Same 100 questions.",
 5: "RECOMPUTED. run_20260910_160111 kivi 52 vs D 50 p=0.86 (17/15), F1 64.1 vs 61.9. vs A 56 p=0.50 (8/12); vs B_int8 57 p=0.36 (7/12) (run_20260907_141517, same questions).",
 6: "RECOMPUTED. CHANGED: refreshed run_20260907_141517: single 57, text 54, A 56%; latency single 1.6, text 7.2, A 8.6 s. The 57/56/54 and 7.8 vs 6.7 s in the original row mixed two runs (old run_20260904_123559: A 57%, 7.8 s, text 6.7 s).",
 7: "RECOMPUTED. run_20260907_222745 A 25/50; zeroed/random 0/50 each p=6.0e-8 (25/0); mismatched 14/50 p=0.0127 (14/3).",
 8: "RECOMPUTED. CHANGED: real vs zeroed/random p<1e-4 holds for Qwen (1.5e-8..6e-8) but NOT for Mistral C (p=0.002) or D (p=0.001); Mistral B_int8/kivi p=7e-9..1.5e-8. Folders: Qwen D/B_int8 run_20260909_080434 (bit-identical duplicate of run_20260908_205938), C/kivi run_20260910_181034; Mistral C/kivi run_20260913_090529, D/B_int8 run_20260916_153013 (duplicate of run_20260913_230847). All n=50.",
 12: "RECOMPUTED. run_20260914_022638 (36 layers = Qwen3-8B), n=50: A real vs zeroed 54 vs 46% p=0.48; vs mismatched 54 vs 64% p=0.30; D vs zeroed p=0.33, vs mismatched p=0.79; random p=1.5e-8 (A), 1.1e-7 (D).",
 15: "UNVERIFIED. No raw C2C result files exist in the repo, worktrees or C2C_external; numbers come from CLAUDE.md findings 16-17 only.",
 16: "UNVERIFIED. Same: no saved per-example C2C results found.",
 17: "RECOMPUTED, matches. 92 paired: LM 18/92=19.6% vs real 51.1% p=2.4e-6 (5/34); vs dropped 19.6% p=1 (3/3); vs padded 7.6% p=0.0127 (14/3); seed1 19.6% (p vs dropped 1), seed2 20.7% (p=1); real this run == saved 100/100.",
 18: "RECOMPUTED, matches. 92 paired: LM 55.4 vs real 54.3 p=1 (12/11); vs dropped 57.6 p=0.727 (3/5); vs padded 28.3 p=4.65e-6 (28/3); real vs dropped p=0.678 (10/13).",
 19: "RECOMPUTED, matches. 54 vs 56% p=0.5 (0/2); final parsed answers differ 3/100, raw differ 11/100; Reasoner identical 100/100, Verifier text differs 43/100.",
 20: "RECOMPUTED, matches; model verified (32 layers). 89 paired: LM 39.3 vs real 52.8 p=0.0227 (6/18); vs dropped 48.3 p=0.169 (9/17); vs padded 24.7 p=0.0192 (20/7). Real this run == saved 100/100.",
 21: "RECOMPUTED, matches (necessity_gold in relay-necessity-curve worktree; 28 layers). hidden 1: 49 vs 41 p=0.185 (18/10); 2: 43 vs 25 p=0.0039 (27/9); all hidden 52 vs 20 p=4.4e-7 (37/5); visible 56 vs 59 p=0.678.",
 22: "RECOMPUTED. CHANGED: full n=100 real 37 vs dropped 25 p=0.0501 (22/10) is NOT below 0.05; stays WEAK. Real vs padded 37 vs 8 p=3e-8 (30/1).",
 24: "RECOMPUTED, matches. 95 paired: LM 11.6 vs dropped 23.2 p=0.0074 (2/13); vs real 37.9 p=4.2e-7 (1/26); shift_control 40.0 vs real p=0.5 (2/0); skipped idx 7,13,27,44,99; kv == saved old run 100/100.",
 25: "RECOMPUTED, matches. 48 paired vs run_20260916_203322: LM 22.9 = kv 22.9 p=1; vs zeroed p=0.0156 (7/0); vs random p=0.0078 (8/0); vs padded mismatched p=0.031 (6/0); finished: LM 70.8 vs kv 77.1 p=0.51. 95 vs this-run real: 21.1 vs 23.2 p=0.727. Skipped idx 8,15,75,84,92. 49/50 real answers identical to saved.",
 28: "RECOMPUTED, matches (all accuracies, p, discordant counts). Bootstrap slopes -3.15 [-4.19,-2.21], -1.75 [-2.15,-1.35], -0.78 [-1.00,-0.56] (2000 resamples; earlier 10000 gave nearly the same).",
 29: "RECOMPUTED, matches. pad10m 58 (vs real p=0.070 (7/1)), fill15m 56 (p=0.557 (15/11)), fill25m 45 (p=0.265 (11/18)); vs unmasked p=2.8e-10, 6.8e-13, 7.8e-10.",
 30: "RECOMPUTED, matches. 17 vs 7 p=0.0129 (12/2); vs dropped p=0.549 (4/7); vs real p=1.05e-8 (3/38).",
 35: "RECOMPUTED (m7_analysis.py). 28 layers? no: model run via --model mistralai (32 layers verified in m7 gate). All table numbers re-derived from results/m7_mask.",
}
out=[]; 
for line in src:
    m = re.match(r'^\| (\d+) \|', line)
    if line.startswith('| # |'):
        out.append(line + ' Verification (2026-11-18) |'); continue
    if line.startswith('|---'):
        out.append(line + '---|'); continue
    if m:
        n = int(m.group(1))
        status = re.search(r'\|\s*(SUPPORTED|WEAK|SUPERSEDED|OPEN)\s*\|\s*$', line).group(1)
        v = V.get(n, 'not re-verified (status ' + status + '; SUPERSEDED/OPEN rows were out of scope; numbers copied from CLAUDE.md/earlier reports)')
        out.append(line + ' ' + v + ' |'); continue
    out.append(line)
t='\n'.join(out)
open('claims_table_verified.md','w',encoding='utf-8').write(t)
