source /c/Users/Student5/Projects/LAKV_runs/lib13.sh
LOG16=$L/overnight16_log.txt; log(){ echo "$(date '+%F %T') $*" >> $LOG16; }
W=/c/Users/Student5/Projects/LAKV_wt/matched-donor/results
f(){ ls $W/$1/run_*/experiment_results.json | tail -n 1; }
cd $MD
cell(){ # NAME MODEL DS PROF REFDIR [REFJSON override]
  local N=$1 REF=${6:-$(f $5)}; t0=$(date +%T)
  if ls results/v16_s3_$N/run_*/experiment_results.json >/dev/null 2>&1; then log "STEP 3 $N already done"; else
  python run.py --mode experiment --model $2 --dataset $3 --profile_path $4 --n_samples 100 --configs A_nopass A_nopass_audit_real_trunc15 $(rd results/v16_s3_$N | sed 's/--output_dir/--output_dir/') > $OUT/logs/v16_s3_$N.log 2>&1; fi
  F=$(ls -t results/v16_s3_$N/run_*/experiment_results.json | head -n 1)
  python -I -X utf8 $L/v13_ident.py "$F" "$REF" A_nopass 100 > $OUT/s4/v16_s3_${N}_ident.txt 2>&1; irc=$?
  { echo "STEP 3 CELL $N ($t0-$(date +%T)) ref=$REF"; cat $OUT/s4/v16_s3_${N}_ident.txt; python -I -X utf8 $L/v16_trunc.py "$F" "$REF" 100; } > $OUT/s4/v16_s3_${N}_table.txt 2>&1
  cat $OUT/s4/v16_s3_${N}_table.txt >> $LOG16; echo "STEP 3 $N | ident rc=$irc | $t0-$(date +%T)" >> $L/progress16.txt
}
log "STEP 3 start; free $(free_gb) GB"
cell q25_2wiki Qwen/Qwen2.5-7B-Instruct 2wikimultihopqa $QPROF v11_2wiki_q25
cell q3_2wiki Qwen/Qwen3-8B 2wikimultihopqa $Q3PROF v13_s3
cell mis_hotpot mistralai/Mistral-7B-Instruct-v0.3 hotpotqa $MPROF m7_mask
cell mis_2wiki mistralai/Mistral-7B-Instruct-v0.3 2wikimultihopqa $MPROF v12_2wiki_mistral
cell q25_hotpot Qwen/Qwen2.5-7B-Instruct hotpotqa $QPROF "" $W/v13_n300/experiment_results.json
tar czf $OUT/s4_v16_s3.tgz results/v16_s3_* 2>/dev/null; log "STEP 3 done, archived"; echo DONE3
