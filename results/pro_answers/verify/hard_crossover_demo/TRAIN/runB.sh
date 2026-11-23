#!/bin/bash
# Part B queue: one process per width (one trace per process), seeds interleaved so seed 1 of every width lands first.
cd <scratch>/work/TRAIN
G="-9.5 -9 -8.5 -8 -7.5 -7 -6.5"
for seed in 1 2; do
  for w in 256 64 128; do
    J=""; for x in $G; do J="$J $w:$x:$seed"; done
    python partB.py B.jsonl 128 16 "$J" >> B.log 2>&1
  done
done
echo QUEUE_DONE >> B.log
