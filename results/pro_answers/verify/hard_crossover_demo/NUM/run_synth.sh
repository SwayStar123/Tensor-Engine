#!/bin/bash
cd <scratch>/work/NUM
export PYTHONPATH=/home/user/Tensor-Engine OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for law in uniform zipf1.0-next zipf1.2-next zipf1.0-unif zipf1.2-unif; do
  python peff.py dense $law 1,2,4,8,16 0,1,2 rows/dense_$law.json
done
