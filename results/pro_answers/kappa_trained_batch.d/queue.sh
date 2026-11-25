#!/bin/bash
# one heavy process at a time: production batches (i.i.d. measured law), the engine validation and decay check,
# more production, then real-text batches
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2
python run_batch.py --batches 6 --seed 201 --rows 256 --held 256 --samples 64 --out runs/h256 >> runs/h256.log 2>&1
python validate.py --batch 1 --replicas 2 --virtual 16 --samples 1024 --wd 0 --out runs/val_b1_v16_r2_wd0.json > runs/val_b1_v16_r2_wd0.log 2>&1
python validate.py --batch 1 --replicas 4 --virtual 16 --samples 1024 --seed 2 --out runs/val_b1.json > runs/val_b1.log 2>&1
python validate.py --batch 2 --replicas 4 --virtual 16 --samples 1024 --out runs/val_b2.json > runs/val_b2.log 2>&1
python validate.py --batch 4 --replicas 3 --virtual 16 --samples 1024 --out runs/val_b4.json > runs/val_b4.log 2>&1
python run_batch.py --batches 6 --seed 207 --rows 256 --held 256 --samples 64 --out runs/h256 >> runs/h256.log 2>&1
python run_batch.py --batches 4 --seed 300 --rows 256 --held 256 --samples 64 --text --out runs/text >> runs/text.log 2>&1
