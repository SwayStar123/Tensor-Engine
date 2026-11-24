#!/bin/bash
# third batch (time-boxed): the referee base for the regression check, KDA at v8, dense at v64 (RSS cap)
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
S=/tmp/claude-0/-home-user-Tensor-Engine/8892cde7-3b54-56c2-a5d4-e5ec3bcfd845/scratchpad
run() { root=$1; tag=$2; name=$3; shift 3; timeout 1500 python replica_cost.py --root $root "$@" --json ${tag}_$name.json > ${tag}_$name.log 2>&1; echo "${tag}_$name exit $?" >> chain3.status; }
run $S/wt10bb ref10bb dense_out_v4_mf1 --variant dense --group out.weight --virtual 4 --max-forwards 1
run $S/wt440 pr440 kda_out_v8_mf1 --variant kda --group out.weight --virtual 8 --max-forwards 1
run $S/wt440 pr440 dense_out_v64_mf1 --variant dense --group out.weight --virtual 64 --max-forwards 1
