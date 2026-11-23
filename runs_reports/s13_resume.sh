# idempotent: continue whatever is unfinished. Steps 4 and 5 resume partial runs and skip finished ones.
L=/c/Users/Student5/Projects/LAKV_runs
grep -q "STEP 3 done" $L/progress13.txt || bash $L/s13_step3r.sh >> $L/sendback/logs/s13_step3r.out 2>&1
grep -q "STEP 4 archived\|^DONE4" $L/sendback/logs/s13_step4.out 2>/dev/null || bash $L/s13_step4.sh >> $L/sendback/logs/s13_step4.out 2>&1
grep -q "^DONE5" $L/sendback/logs/s13_step5.out 2>/dev/null || bash $L/s13_step5.sh >> $L/sendback/logs/s13_step5.out 2>&1
echo ALLDONE > $L/sendback/logs/s13_master.done
