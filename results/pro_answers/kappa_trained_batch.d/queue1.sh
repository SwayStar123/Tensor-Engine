#!/bin/bash
# one heavy process at a time: recursion replicate and sample-count check on batch 100, then production batches
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2
python run_batch.py --batches 1 --seed 100 --samples 64 --rep 1 --out runs/b256_s64_rep1 > runs/b256_s64_rep1.log 2>&1
python run_batch.py --batches 1 --seed 100 --samples 256 --out runs/b256_s256 > runs/b256_s256.log 2>&1
python run_batch.py --batches 5 --seed 101 --samples 64 --out runs/b256_s64 >> runs/b256_s64.log 2>&1
