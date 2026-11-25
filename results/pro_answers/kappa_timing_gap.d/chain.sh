#!/bin/bash
# sequential, uncontended; usage: chain.sh
D=/home/user/Tensor-Engine/results/pro_answers/kappa_timing_gap.d
run() { # tag root variant virtual batch maxfwd
  tag=$1; root=$2; var=$3; v=$4; b=$5; mf=$6
  name=${tag}_${var}_out_v${v}_B${b}$( [ "$mf" != 0 ] && echo _mf$mf )
  echo "$(date +%T) start $name load1=$(cut -d' ' -f1 /proc/loadavg)" >> $D/chain.status
  timeout 1800 python $D/replica_cost.py --root $root --variant $var --virtual $v --batch $b --max-forwards $mf --rss-cap-gb 12 --json $D/$name.json > $D/$name.log 2>&1
  echo "$(date +%T) end $name exit=$?" >> $D/chain.status
}
for spec in "cur /home/user/Tensor-Engine" "p430 /home/user/wt430" "master /home/user/wtmaster"; do
  set -- $spec
  run $1 $2 dense 4 1 0
  run $1 $2 dense 4 3 0
  run $1 $2 dense 8 1 1
  run $1 $2 dense 16 1 1
  run $1 $2 gdn 8 1 1
  run $1 $2 kda 8 1 1
done
