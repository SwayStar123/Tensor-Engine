#!/bin/bash
# Task C queue: waits for task A's queue, runs one (width, seed) block at a time; a B/pending.sh runs between blocks.
cd <scratch>/work2/NUM2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
until grep -q QUEUE_DONE A/runA.log; do sleep 10; done
G1="-8.75 -8.5 -8.25 -8 -7.75 -7.5 -7.25"
G2="-9 -8.75 -8.5 -8.25 -8 -7.75 -7.5"
block() { if [ -f B/pending.sh ]; then mv B/pending.sh B/running.sh; bash B/running.sh >> B/B.log 2>&1; mv B/running.sh B/done_$(date +%s).sh; fi
          echo "== width $1 seed $2" >> C/C.log; python lrgrid.py $1 "$2" "$3" >> C/C.log 2> >(grep -v "HiGHS\|THIRD_PARTY\|Warning\|detach\|losses.append" >> C/err.log); }
for pair in "1 2" "3 4"; do
  for w in 64 128; do for s in $pair; do block $w $s "$G1"; done; done
  for s in $pair; do block 256 $s "$G2"; done
done
echo QUEUE_DONE >> C/C.log
