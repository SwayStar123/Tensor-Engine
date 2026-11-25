#!/bin/bash
D=/home/user/Tensor-Engine/results/pro_answers/kappa_timing_gap.d
for v in 16 32; do name=cur_kda_out_v${v}_B1_mf1
 echo "$(date +%T) start $name load1=$(cut -d' ' -f1 /proc/loadavg)" >> $D/chain4.status
 timeout 1500 python $D/replica_cost.py --root /home/user/Tensor-Engine --variant kda --virtual $v --max-forwards 1 --rss-cap-gb 12 --json $D/$name.json > $D/$name.log 2>&1
 echo "$(date +%T) end $name" >> $D/chain4.status
done
