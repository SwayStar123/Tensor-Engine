#!/bin/bash
cd <scratch>/work/NUM
while pgrep -f run_synth.sh > /dev/null; do sleep 10; done
export PYTHONPATH=/home/user/Tensor-Engine OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for law in real-next real-unif real-shuf; do
  python peff.py dense $law 1,2,4,8,16 0,1,2 rows/dense_$law.json ../DATA/tokens_8M.npy
done
