#!/bin/bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"
for g in out.weight norm.weight; do for v in 1 2 4; do for m in disjoint coinc; do
  timeout 900 python engine_rows.py --variant dense --group $g --virtual $v --mode $m --seeds 0-39 >> c1_dense_${g}_v${v}_${m}.jsonl 2>> c1.err
done; done; done
echo done > c1.status
