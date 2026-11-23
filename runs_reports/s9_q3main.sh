source /c/Users/Student5/Projects/LAKV_runs/env.sh
LOGP=/c/Users/Student5/Projects/LAKV_runs/progress9.txt
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
Q3="--model Qwen/Qwen3-8B --dataset hotpotqa --profile_path /c/Users/Student5/Projects/LAKV/profiles/run_20260909_141104/qwen3-8b_hotpotqa.json"
st=$(date +%T)
python run.py --mode experiment $Q3 --configs A_nopass A_nopass_audit_dropped A_nopass_audit_real_pad10 A_nopass_audit_real_pad10_maskzero A_nopass_audit_real_fill15 A_nopass_audit_real_fill15_maskzero --n_samples 100 --output_dir results/v9_q3_mask > $OUT/logs/v9_q3_mask.log 2>&1
echo "STEP 3 | qwen3 mask n=100 exit=$? | start $st end $(date +%T)" >> $LOGP
P=/c/Users/Student5/Projects/LAKV/profiles/run_20260907_121313/mistral-7b-instruct-v0_3_hotpotqa.json
st=$(date +%T)
python run.py --mode experiment --model mistralai/Mistral-7B-Instruct-v0.3 --dataset hotpotqa --profile_path $P --configs A_nopass_region_passages_only A_nopass_region_reasoning_only --n_samples 100 --output_dir results/v9_region_mistral > $OUT/logs/v9_region_mistral.log 2>&1
echo "STEP 2b | mistral region n=100 exit=$? | start $st end $(date +%T)" >> $LOGP
