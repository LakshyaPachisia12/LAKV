source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
for S in 1 2; do
  st=$(date +%T)
  python run.py --mode experiment $COMMON --configs A_nopass_audit_length_matched --n_samples 100 --length_matched_pool_size 100 --donor_pool_dir $POOLS/lm_nopass --audit_donor_seed $S --output_dir results/seed_nopass_s$S > /c/Users/Student5/Projects/LAKV_runs/sendback/logs/md_nopass_seed$S.log 2>&1
  echo "PART B | donor seed $S run exit=$? | start $st end $(date +%T)" >> /c/Users/Student5/Projects/LAKV_runs/progress.txt
done
echo done > /c/Users/Student5/Projects/LAKV_runs/partB.done
