#!/bin/bash
# After the gdn / kda checkpoints exist: feature checks, then the frozen-preconditioner diagnostic (Adam's own v-hat at
# k = 100) for dense and gdn.
cd "$(dirname "$0")"
until [ -f data/ckpt/gdn_k100.pt ] && [ -f data/ckpt/kda_k100.pt ]; do sleep 10; done
./run_feature.sh gdn
./run_feature.sh kda
for a in dense gdn; do
  python lm_kernel.py $a --n-seq 64 --threads 2 --state data/ckpt/${a}_k100.pt --adam-v --out data/v_${a}_k100.npz >> logs/feature.log 2>&1
done
