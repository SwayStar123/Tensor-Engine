#!/bin/bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"
R="timeout 900 python engine_rows.py"
$R --variant dense --group out.weight --virtual 4 --mode coinc --seeds 0-15 >> c1_dense_out.weight_v4_coinc.jsonl 2>> c1.err
for v in 1 2 4; do for m in disjoint coinc; do
  $R --variant dense --group norm.weight --virtual $v --mode $m --seeds 0-15 >> c1_dense_norm.weight_v${v}_${m}.jsonl 2>> c1.err
done; done
for m in disjoint coinc; do $R --variant dense --group tok.weight --virtual 1 --mode $m --seeds 0-3 >> c1_dense_tok.weight_v1_${m}.jsonl 2>> c1.err; done
$R --variant dense --group norm.weight --virtual 1 --vocab 50304 --mode raw --seeds 0-5 >> c2_dense_norm_full_v1.jsonl 2>> c1.err
for m in disjoint coinc; do $R --variant gdn --group out.weight --virtual 1 --mode $m --seeds 0-5 >> c3_gdn_out.weight_v1_${m}.jsonl 2>> c1.err; done
$R --variant gdn --group norm.weight --virtual 1 --mode raw --seeds 0-3 >> c2_gdn_norm_v1_raw.jsonl 2>> c1.err
timeout 900 python c3_mixer.py 20000 > c3_mixer.log 2>&1
timeout 900 python c4_chain.py 1 400 > c4_chain_w1.log 2>&1
timeout 900 python c6_controls.py 24000 > c6_controls.log 2>&1
$R --variant gdn --group out.weight --virtual 2 --mode disjoint --seeds 0-3 >> c3_gdn_out.weight_v2_disjoint.jsonl 2>> c1.err
echo done > c2.status
