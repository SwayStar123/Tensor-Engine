#!/bin/bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")"
run() { [ -f $1_w$2_s$3.npz ] || timeout 3000 python joint.py $1 $2 16 4 128 $3 $4 $1_w$2_s$3.npz > $1_w$2_s$3.out 2>&1; }
while pgrep -f diag_w2.py > /dev/null; do sleep 2; done
run dense 64 1 12; run dense 128 1 12; run dense 256 1 8
run dense 64 2 12; run dense 128 2 12
run kda 64 1 6; run kda 128 1 6
run dense 256 2 8
run dense 64 3 12; run dense 128 3 12
run kda 64 2 6; run kda 128 2 6
run dense 64 4 12; run dense 128 4 12; run dense 256 3 8
