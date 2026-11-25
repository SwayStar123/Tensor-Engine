#!/bin/bash
# one process at a time, each <= 30 min (timeout) and <= 4 GB: production batches (i.i.d. measured law), the engine
# validation and decay check, real-text batches
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2
T="timeout 1780"
prod() { for s in "$@"; do $T python run_batch.py --batches 1 --seed $s --rows 256 --held 256 --samples 64 --out runs/h256 >> runs/h256.log 2>&1; done; }
$T python validate.py --batch 1 --replicas 2 --virtual 16 --samples 1024 --wd 0 --out runs/val_b1_v16_r2_wd0.json > runs/val_b1_v16_r2_wd0.log 2>&1
$T python validate.py --batch 1 --replicas 3 --virtual 16 --samples 1024 --seed 2 --out runs/val_b1.json > runs/val_b1.log 2>&1
prod 203 204 205 206
$T python validate.py --batch 2 --replicas 2 --virtual 16 --samples 1024 --out runs/val_b2.json > runs/val_b2.log 2>&1
prod 207 208 209 210
$T python validate.py --batch 4 --replicas 2 --virtual 16 --samples 1024 --out runs/val_b4.json > runs/val_b4.log 2>&1
for s in 300 301 302 303; do $T python run_batch.py --batches 1 --seed $s --rows 256 --held 256 --samples 64 --text --out runs/text >> runs/text.log 2>&1; done
prod 211 212 213 214
