#!/bin/bash
# Task A queue, one process at a time.
cd <scratch>/work2/NUM2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p A
run() { n=$1; shift; [ -f A/$n.json ] && return; echo "== $n $*" >> A/runA.log; python spike.py A/$n.json "$@" 2>&1 | grep -v "HiGHS\|THIRD_PARTY\|Warning\|detach\|losses.append" >> A/runA.log; }
run base_s1 --width 256 --lr -8 --batch 8
run lr-9 --width 256 --lr -9 --batch 8
run lr-7 --width 256 --lr -7 --batch 8
run B2 --width 256 --lr -8 --batch 2
run B32 --width 256 --lr -8 --batch 32
run w128 --width 128 --lr -8 --batch 8 --head-dim 16
run w512 --width 512 --lr -8 --batch 8
run nowarm --width 256 --lr -8 --batch 8 --warmup 0
run demowarm --width 256 --lr -8 --batch 8 --steps 512
run base_s2 --width 256 --lr -8 --batch 8 --seed 2
run ctl_uniform --width 256 --lr -8 --batch 8 --data uniform --stop 16
run ctl_shuffle --width 256 --lr -8 --batch 8 --data shuffle --stop 16
run w256hd16 --width 256 --lr -8 --batch 8 --head-dim 16
echo QUEUE_DONE >> A/runA.log
