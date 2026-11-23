source /c/Users/Student5/Projects/LAKV_runs/lib13.sh
cd $MD
R="A_nopass_region_passages_only A_nopass_region_reasoning_only"
log "STEP 5 start (region ablation); free $(free_gb) GB"
t0=$(date +%T)
run_done results/v13_s5_q25_2wiki || python run.py --mode experiment --model Qwen/Qwen2.5-7B-Instruct --dataset 2wikimultihopqa --profile_path $QPROF --n_samples 100 $(rd results/v13_s5_q25_2wiki) --configs $R > $OUT/logs/v13_s5_q25_2wiki.log 2>&1
e=$?; log "STEP 5 Qwen2.5 2Wiki exit=$e ($t0-$(date +%T))"; prog "STEP 5 q25 2wiki | exit $e | $t0-$(date +%T)"
t0=$(date +%T)
run_done results/v13_s5_q3_hotpot || python run.py --mode experiment --model Qwen/Qwen3-8B --dataset hotpotqa --profile_path $Q3PROF --n_samples 100 $(rd results/v13_s5_q3_hotpot) --configs $R > $OUT/logs/v13_s5_q3_hotpot.log 2>&1
e=$?; log "STEP 5 Qwen3 HotpotQA exit=$e ($t0-$(date +%T))"; prog "STEP 5 q3 hotpot | exit $e | $t0-$(date +%T)"
tar czf $OUT/s4_v13_s5.tgz results/v13_s5_q25_2wiki results/v13_s5_q3_hotpot 2>/dev/null; log "STEP 5 archived"; echo DONE5
