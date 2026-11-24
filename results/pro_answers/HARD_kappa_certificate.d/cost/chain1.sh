#!/bin/bash
# sequential heavy jobs (designated heavy runner: 3 threads, RSS cap 10 GB, 25 min each)
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
R=/tmp/claude-0/-home-user-Tensor-Engine/8892cde7-3b54-56c2-a5d4-e5ec3bcfd845/scratchpad/wt440
run() { name=$1; shift; timeout 1500 python replica_cost.py --root $R "$@" --json pr440_$name.json > pr440_$name.log 2>&1; echo "$name exit $?" >> chain1.status; }
run gdn_out_v4 --variant gdn --group out.weight --virtual 4
run dense_out_v8_mf2 --variant dense --group out.weight --virtual 8 --max-forwards 2
run dense_out_v16_mf1 --variant dense --group out.weight --virtual 16 --max-forwards 1
run gdn_out_v8_mf1 --variant gdn --group out.weight --virtual 8 --max-forwards 1
run dense_out_v32_mf1 --variant dense --group out.weight --virtual 32 --max-forwards 1
