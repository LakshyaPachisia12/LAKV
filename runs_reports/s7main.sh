source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
P=/c/Users/Student5/Projects/LAKV/profiles/run_20260907_121313/mistral-7b-instruct-v0_3_hotpotqa.json
st=$(date +%T)
python run.py --mode experiment --model mistralai/Mistral-7B-Instruct-v0.3 --dataset hotpotqa --profile_path $P --configs A_nopass A_nopass_audit_dropped A_nopass_audit_real_pad10 A_nopass_audit_real_pad10_maskzero A_nopass_audit_real_fill15 A_nopass_audit_real_fill15_maskzero --n_samples 100 --output_dir results/m7_mask > $OUT/logs/m7_mask.log 2>&1
echo "STEP 2 | Mistral mask n=100 exit=$? | start $st end $(date +%T)" >> /c/Users/Student5/Projects/LAKV_runs/progress7.txt
