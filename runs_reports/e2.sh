source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
st=$(date +%T)
python run.py --mode experiment $COMMON --n_samples 100 --output_dir results/dose_p1 --configs A_nopass_audit_real_pad5 A_nopass_audit_real_fill10 A_nopass_audit_real_pad10 A_nopass_audit_real_fill25 A_nopass_audit_real_pad7 A_nopass_audit_real_fill15 A_nopass_audit_real_trunc50 A_nopass_audit_real_trunc25 > $OUT/logs/dose_p1.log 2>&1
echo "STEP 2 | dose p1 run exit=$? | start $st end $(date +%T)" >> /c/Users/Student5/Projects/LAKV_runs/progress5.txt
