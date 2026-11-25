#!/bin/bash
# after queue1: the decay check and the engine validation at B = 1, 2, 4 (one heavy process at a time)
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2
while pgrep -f queue1.sh > /dev/null; do sleep 30; done
python validate.py --batch 1 --replicas 2 --virtual 16 --samples 512 --wd 0 --out runs/val_b1_v16_r2_wd0.json > runs/val_b1_v16_r2_wd0.log 2>&1
python validate.py --batch 1 --replicas 6 --virtual 16 --samples 1024 --seed 2 --out runs/val_b1.json > runs/val_b1.log 2>&1
python validate.py --batch 2 --replicas 6 --virtual 16 --samples 1024 --out runs/val_b2.json > runs/val_b2.log 2>&1
python validate.py --batch 4 --replicas 4 --virtual 16 --samples 1024 --out runs/val_b4.json > runs/val_b4.log 2>&1
