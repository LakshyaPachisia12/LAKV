source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
st=$(date +%T)
python run.py --mode experiment $COMMON --n_samples 5 --output_dir results/sanity_dose --configs A_nopass_audit_real_pad1 A_nopass_audit_real_pad2 A_nopass_audit_real_pad5 A_nopass_audit_real_pad10 A_nopass_audit_real_fill1 A_nopass_audit_real_fill2 A_nopass_audit_real_fill5 A_nopass_audit_real_fill10 > $OUT/logs/sanity_dose.log 2>&1
echo "STEP 1 | dose sanity run exit=$? | start $st end $(date +%T)" >> /c/Users/Student5/Projects/LAKV_runs/progress5.txt
