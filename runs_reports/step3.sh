source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
st=$(date +%T)
python scripts/rlm_repl_kv_check.py --n 100 --channels kv kv_audit_length_matched --length_matched_pool_size 100000 --max_pool_sessions 100 --donor_pool_dir $POOLS/rlm_lm --output_dir results/rlm_lm > $OUT/logs/rlm_lm_full.log 2>&1
echo "STEP 3 | rlm full run exit=$? | start $st end $(date +%T)" >> /c/Users/Student5/Projects/LAKV_runs/progress4.txt
touch /c/Users/Student5/Projects/LAKV_runs/step3.done
