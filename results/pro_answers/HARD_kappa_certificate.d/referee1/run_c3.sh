#!/bin/bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"
until [ -f c2.status ]; do sleep 10; done
for m in disjoint coinc; do timeout 900 python engine_rows.py --variant dense --group tok.weight --virtual 2 --mode $m --seeds 0-5 >> c1_dense_tok.weight_v2_${m}.jsonl 2>> c1.err; done
for w in 1 2 4; do timeout 900 python c1_real.py $w $((2400 / w)) > c1_real_w$w.log 2>&1; done
timeout 900 python c4_chain.py 1 1200 > c4_chain_w1_1200.log 2>&1
echo done > c3.status
