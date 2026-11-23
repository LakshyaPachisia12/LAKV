source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
P=/c/Users/Student5/Projects/LAKV/profiles/run_20260907_121313/mistral-7b-instruct-v0_3_hotpotqa.json
date +%T > /c/Users/Student5/Projects/LAKV_runs/s12_main.start
python run.py --mode experiment --model mistralai/Mistral-7B-Instruct-v0.3 --dataset 2wikimultihopqa --profile_path $P --n_samples 100 --output_dir results/v12_2wiki_mistral --configs A_nopass A_nopass_audit_dropped A_nopass_audit_real_pad10 A_nopass_audit_real_pad10_maskzero A_nopass_audit_real_fill15 A_nopass_audit_real_fill15_maskzero > $OUT/logs/v12_2wiki_mistral.log 2>&1
echo "run exit=$?"; date +%T; echo DONE
