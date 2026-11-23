#!/bin/bash
cd <scratch>/work/NUM
export PYTHONPATH=/home/user/Tensor-Engine OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for v in gdn kda; do for law in real-next uniform; do
  ./guard.sh python peff.py $v $law 1,2,4 0,1,2 rows/hyb_${v}_$law.json ../DATA/tokens_8M.npy
done; done
