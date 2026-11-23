source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
date +%T > /c/Users/Student5/Projects/LAKV_runs/s11_main.start
python run.py --mode experiment --model Qwen/Qwen2.5-7B-Instruct --dataset 2wikimultihopqa --profile_path $PROFILE --n_samples 100 --hide_seed 0 --output_dir results/v11_2wiki_q25 --configs A_nopass A_nopass_audit_dropped A_nopass_audit_real_pad10 A_nopass_audit_real_pad10_maskzero A_nopass_audit_real_fill15 A_nopass_audit_real_fill15_maskzero A A_audit_dropped A_hidegold1 A_hidegold1_audit_dropped A_hidegold2 A_hidegold2_audit_dropped > $OUT/logs/v11_2wiki_q25.log 2>&1
echo "run exit=$?"; date +%T; echo DONE
