#!/bin/bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")"
while pgrep -f run_dense.sh > /dev/null; do sleep 3; done
for f in dense_w*_s*.npz; do
  w=$(echo $f | sed 's/dense_w\([0-9]*\)_s.*/\1/'); s=$(echo $f | sed 's/.*_s\([0-9]*\).npz/\1/')
  [ -f t2_dense_w${w}_s${s}.npz ] || timeout 900 python t2.py dense $w $s > t2_dense_w${w}_s${s}.out 2>&1
done
timeout 900 python kda_exec.py kda 64 1 > kda_exec_w64_s1.out 2>&1
timeout 900 python kda_exec.py kda 128 1 > kda_exec_w128_s1.out 2>&1
timeout 1500 python joint.py gdn 64 16 4 128 1 6 gdn_w64_s1.npz > gdn_w64_s1.out 2>&1
timeout 1500 python joint.py gdn 128 16 4 128 1 6 gdn_w128_s1.npz > gdn_w128_s1.out 2>&1
