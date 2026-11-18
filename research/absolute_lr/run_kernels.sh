#!/bin/bash
# Kernel statistics at init: N=4096 rows for seeds 0-2, N=8192 rows for seed 0.
cd "$(dirname "$0")"
for a in dense gdn kda; do for s in 0 1 2; do
  f=data/k_${a}_s${s}_n4096.npz; [ -f $f ] || python lm_kernel.py $a --seed $s --n-seq 128 --threads 2 --out $f >> logs/kernels.log 2>&1
done; done
for a in dense gdn kda; do
  python lm_kernel.py $a --seed 0 --n-seq 256 --threads 2 --out data/k_${a}_s0_n8192.npz >> logs/kernels.log 2>&1
done
