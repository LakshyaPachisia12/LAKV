source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
PL=/c/Users/Student5/Projects/LAKV_runs/pools/fanin_lm2
LOGP=/c/Users/Student5/Projects/LAKV_runs/progress8.txt
run() { # name childidx seed channels
  st=$(date +%T)
  python scripts/recursive_poc_check.py --n 100 --channels $4 --causal_audit_child_idx $2 --audit_donor_seed $3 --length_matched_pool_size 100 --donor_pool_dir $PL --output_dir results/fanin_h3_$1 > $OUT/logs/fanin_h3_$1.log 2>&1
  rc=$?
  python scripts/check_new_arms.py $(latest results/fanin_h3_$1)/transcripts.json > $OUT/s3/fanin_h3_$1_check.txt 2>&1
  echo "STEP 3 | fanin $1 exit=$rc check_exit=$? | start $st end $(date +%T)" >> $LOGP
}
run child0 0 0 "kv kv_audit_length_matched"
run child1 1 0 "kv_audit_length_matched"
run seed1 all 1 "kv_audit_length_matched"
run seed2 all 2 "kv_audit_length_matched"
echo "STEP 3 | all fanin arms finished" >> $LOGP
