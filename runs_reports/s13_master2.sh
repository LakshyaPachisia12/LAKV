L=/c/Users/Student5/Projects/LAKV_runs
for s in 3r 4 5; do bash $L/s13_step$s.sh > $L/sendback/logs/s13_step$s.out 2>&1; done
echo ALLDONE > $L/sendback/logs/s13_master.done
