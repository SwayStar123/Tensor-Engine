#!/bin/bash
# Task C queue, reordered under CPU contention: widths 64 and 256 first (seed by seed), width 128 last.
cd <scratch>/work2/NUM2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
while pgrep -f "python lrgrid.py" > /dev/null; do sleep 5; done
G1="-8.75 -8.5 -8.25 -8 -7.75 -7.5 -7.25"
G2="-9 -8.75 -8.5 -8.25 -8 -7.75 -7.5"
block() { echo "== width $1 seed $2" >> C/C.log; python lrgrid.py $1 "$2" "$3" >> C/C.log 2> >(grep -v "HiGHS\|THIRD_PARTY\|Warning\|detach\|losses.append" >> C/err.log); }
for s in 1 2 3 4; do block 64 $s "$G1"; block 256 $s "$G2"; done
for s in 1 2 3 4; do block 128 $s "$G1"; done
echo QUEUE_DONE >> C/C.log
