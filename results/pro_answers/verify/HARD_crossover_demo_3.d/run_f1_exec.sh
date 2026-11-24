#!/bin/sh
# REF_TOKENS=tokens.npy sh run_f1_exec.sh : width 128 at 2^-8 (3 seeds), 2^-7 and width 256 (1 seed each), 40 updates
for job in "128 -8 1" "128 -8 2" "128 -8 3" "128 -7 1" "256 -8 1"; do
  set -- $job
  python f1_exec.py $1 $2 $3 8 128 40 > out/f1_exec_w$1_lr$2_s$3.json 2> /dev/null
done
