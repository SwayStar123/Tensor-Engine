#!/bin/bash
cd <scratch>/work/NUM
export PYTHONPATH=$PWD/repo43:$PWD OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for law in zipf1.0-next uniform; do
  python fs_zipf.py "llama dense" 8 16 1,2,4,8,16 0,1,2,3,4,5,6,7 $law rows/fs_dense_T128_$law.json
done
