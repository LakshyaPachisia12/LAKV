source /c/Users/Student5/Projects/LAKV_runs/lib13.sh
W=/c/Users/Student5/Projects/LAKV_wt/matched-donor/results
f(){ ls $W/$1/run_*/experiment_results.json | tail -n 1; }
log "STEP 1 start; free $(free_gb) GB"
lm_cell 1a_mistral_hotpot mistralai/Mistral-7B-Instruct-v0.3 hotpotqa $MPROF "$(f m7_mask)" 0.715 64
lm_cell 1b_qwen3_hotpot Qwen/Qwen3-8B hotpotqa $Q3PROF "$(f v9_q3_mask)" 0.80 64
lm_cell 1c_q25_2wiki Qwen/Qwen2.5-7B-Instruct 2wikimultihopqa $QPROF "$(f v11_2wiki_q25)" 0.115 100
lm_cell 1d_mistral_2wiki mistralai/Mistral-7B-Instruct-v0.3 2wikimultihopqa $MPROF "$(f v12_2wiki_mistral)" 0.715 64
log "STEP 1 done"; prog "STEP 1 done (see CELL lines)"; echo DONE1
