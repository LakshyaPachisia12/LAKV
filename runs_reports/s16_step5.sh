source /c/Users/Student5/Projects/LAKV_runs/lib13.sh
LOG16=$L/overnight16_log.txt; log(){ echo "$(date '+%F %T') $*" >> $LOG16; }
cd $MD
P=$(pool_size 0.365 64); log "STEP 5 pool size = floor(($(free_gb)-14)/0.365) cap 64 = $P (same donors idx 100+ as 1d)"
for S in 1 2; do t0=$(date +%T)
  python run.py --mode experiment --model mistralai/Mistral-7B-Instruct-v0.3 --dataset 2wikimultihopqa --profile_path $MPROF --n_samples 100 --audit_donor_seed $S --length_matched_pool_size $P --donor_pool_dir $POOLS/p16_s5_seed$S --configs A_nopass_audit_length_matched $(rd results/v16_s5_seed$S) > $OUT/logs/v16_s5_seed$S.log 2>&1
  e=$?; log "STEP 5 seed $S exit=$e ($t0-$(date +%T))"; echo "STEP 5 seed $S | exit $e | $t0-$(date +%T)" >> $L/progress16.txt
  python scripts/check_matched_donors.py "$(ls -t results/v16_s5_seed$S/run_*/experiment_results.json | head -n 1)" | tail -n 6 >> $LOG16
  rm -rf $POOLS/p16_s5_seed$S
done
W=/c/Users/Student5/Projects/LAKV_wt/matched-donor/results
python -I -X utf8 $L/v16_seeds.py > $OUT/s4/v16_s5_table.txt 2>&1; cat $OUT/s4/v16_s5_table.txt >> $LOG16
tar czf $OUT/s4_v16_s5.tgz results/v16_s5_seed1 results/v16_s5_seed2 2>/dev/null; log "STEP 5 archived, free $(free_gb) GB"; echo DONE5
