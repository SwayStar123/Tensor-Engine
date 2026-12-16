export OMP_NUM_THREADS=3
for lr in 0.03 0.3; do python sweep.py $lr 1,2,4,8,16,32 6 /tmp/claude-0/s/754469149382/scratchpad/lazy/full; done
echo ALLDONE
