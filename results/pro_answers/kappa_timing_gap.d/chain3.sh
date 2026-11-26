#!/bin/bash
D=/home/user/Tensor-Engine/results/pro_answers/kappa_timing_gap.d
r() { name=$1; shift; echo "$(date +%T) start $name load1=$(cut -d' ' -f1 /proc/loadavg)" >> $D/chain3.status
 timeout 1500 python $D/replica_cost.py "$@" --max-forwards 1 --rss-cap-gb 12 --json $D/$name.json > $D/$name.log 2>&1; echo "$(date +%T) end $name" >> $D/chain3.status; }
C=/home/user/Tensor-Engine
r cur_dense_out_v32_B1_mf1 --root $C --variant dense --virtual 32
r cur_dense_out_v64_B1_mf1 --root $C --variant dense --virtual 64
r p430_dense_out_v32_B1_mf1 --root /home/user/wt430 --variant dense --virtual 32
r p430_dense_out_v64_B1_mf1 --root /home/user/wt430 --variant dense --virtual 64
r cur_gdn_out_v64_B1_mf1 --root $C --variant gdn --virtual 64
# contention test: 3 busy loops + GDN v8
busy=()
for i in 1 2 3; do timeout 1500 python -c "while 1: pass" & busy+=($!); done
r contended3_cur_gdn_out_v8_B1_mf1 --root $C --variant gdn --virtual 8
kill "${busy[@]}" 2>/dev/null
wait "${busy[@]}" 2>/dev/null
