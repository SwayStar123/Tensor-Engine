#!/bin/bash
# Validation sweeps: 13-point half-octave grid, 3 seeds, 3 archs; 3 processes.
cd "$(dirname "$0")"
for s in 0 1 2; do for a in dense gdn kda; do echo "$a $s"; done; done |   xargs -P 3 -n 2 sh -c 'python lm_sweep.py $0 --lrs 0.0005,0.000707,0.001,0.00141,0.002,0.00283,0.004,0.00566,0.008,0.0113,0.016,0.0226,0.032 --seeds $1 --out logs/sweep_$0.jsonl >> logs/sweep_$0_s$1.log 2>&1'
