source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
st=$(date +%T)
python run.py --mode experiment $COMMON --n_samples 5 --output_dir results/sanity_mask --configs A_nopass_audit_real_pad10_maskzero A_nopass_audit_real_fill15_maskzero A_nopass_audit_real_fill25_maskzero > $OUT/logs/sanity_mask.log 2>&1
echo "STEP 3 | mask sanity run exit=$? | start $st end $(date +%T)" >> /c/Users/Student5/Projects/LAKV_runs/progress6.txt
