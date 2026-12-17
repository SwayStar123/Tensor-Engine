export OMP_NUM_THREADS=3
cd /tmp/claude-0/s/754469149382/scratchpad/abc
for lr in 0.03 0.3; do for rg in fresh fixed; do python run.py $rg $lr A,B,C 6; done; done
echo ALLDONE
