source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
st=$(date +%T)
python run.py --mode experiment $COMMON --n_samples 5 --output_dir results/sanity_corrupt --configs A_nopass A_nopass_audit_real_pad25 A_nopass_audit_real_pad50 A_nopass_audit_real_trunc25 A_nopass_audit_real_trunc50 A_nopass_audit_real_fill25 A_nopass_audit_real_fillhead50 > $OUT/logs/sanity_corrupt.log 2>&1
echo "STEP 1 | sanity run exit=$? | start $st end $(date +%T)" >> /c/Users/Student5/Projects/LAKV_runs/progress4.txt
touch /c/Users/Student5/Projects/LAKV_runs/step1.done
