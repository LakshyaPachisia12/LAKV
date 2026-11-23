source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
st=$(date +%T)
python run.py --mode experiment $COMMON --n_samples 100 --output_dir results/mask_p1 --resume_dir results/mask_p1/run_20261117_184517 --configs A_nopass_audit_real_pad10_maskzero A_nopass_audit_real_fill15_maskzero A_nopass_audit_real_fill25_maskzero A_nopass_audit_mismatched_maskzero > $OUT/logs/mask_p1_resume.log 2>&1
echo "STEP 4 | mask p1 resume (mismatched_maskzero) exit=$? | start $st end $(date +%T)" >> /c/Users/Student5/Projects/LAKV_runs/progress6.txt
