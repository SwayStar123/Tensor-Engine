#!/bin/bash
D=/home/user/Tensor-Engine/results/pro_answers/kappa_timing_gap.d
for spec in "p430 /home/user/wt430" "cur /home/user/Tensor-Engine"; do
  set -- $spec; name=$1_gdn_out_v32_B1_mf1
  echo "$(date +%T) start $name load1=$(cut -d' ' -f1 /proc/loadavg)" >> $D/chain2.status
  timeout 1500 python $D/replica_cost.py --root $2 --variant gdn --virtual 32 --max-forwards 1 --rss-cap-gb 12 --json $D/$name.json > $D/$name.log 2>&1
  echo "$(date +%T) end $name" >> $D/chain2.status
done
