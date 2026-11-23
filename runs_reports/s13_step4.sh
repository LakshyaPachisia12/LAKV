source /c/Users/Student5/Projects/LAKV_runs/lib13.sh
cd $MD
log "STEP 4 start (need curve, Mistral + Qwen3 HotpotQA); free $(free_gb) GB"
H="A_hidegold1 A_hidegold1_audit_dropped A_hidegold2 A_hidegold2_audit_dropped"
# Mistral: saved visible A (n=100) exists, visible dropped does not -> run A_audit_dropped too. Qwen3: neither visible arm saved at n=100 -> run A and A_audit_dropped.
t0=$(date +%T)
run_done results/v13_s4_mistral || python run.py --mode experiment --model mistralai/Mistral-7B-Instruct-v0.3 --dataset hotpotqa --profile_path $MPROF --n_samples 100 $(rd results/v13_s4_mistral) --configs $H A_audit_dropped > $OUT/logs/v13_s4_mistral.log 2>&1
e=$?; F="$(latest results/v13_s4_mistral)/experiment_results.json"; log "STEP 4 Mistral exit=$e ($t0-$(date +%T))"; prog "STEP 4 mistral | exit $e | $t0-$(date +%T)"
for g in 1 2; do python -I -X utf8 $L/v13_hidecheck.py "$F" A_hidegold$g A_hidegold${g}_audit_dropped >> $OUT/s4/v13_s4_hidecheck.txt 2>&1; done
t0=$(date +%T)
run_done results/v13_s4_qwen3 || python run.py --mode experiment --model Qwen/Qwen3-8B --dataset hotpotqa --profile_path $Q3PROF --n_samples 100 $(rd results/v13_s4_qwen3) --configs $H A A_audit_dropped > $OUT/logs/v13_s4_qwen3.log 2>&1
e=$?; F3="$(latest results/v13_s4_qwen3)/experiment_results.json"; log "STEP 4 Qwen3 exit=$e ($t0-$(date +%T))"; prog "STEP 4 qwen3 | exit $e | $t0-$(date +%T)"
for g in 1 2; do python -I -X utf8 $L/v13_hidecheck.py "$F3" A_hidegold$g A_hidegold${g}_audit_dropped >> $OUT/s4/v13_s4_hidecheck.txt 2>&1; done
cat $OUT/s4/v13_s4_hidecheck.txt >> $L/overnight13_log.txt
tar czf $OUT/s4_v13_s4.tgz results/v13_s4_mistral results/v13_s4_qwen3 2>/dev/null; log "STEP 4 archived"; echo DONE4
