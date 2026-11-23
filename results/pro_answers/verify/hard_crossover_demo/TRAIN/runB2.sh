#!/bin/bash
cd <scratch>/work/TRAIN
until grep -q QUEUE_DONE B.log; do sleep 10; done
J=""; for x in -8 -8.5 -7.5 -9 -7; do J="$J 512:$x:1"; done
python partB.py B.jsonl 128 16 "$J" >> B.log 2>&1
echo QUEUE2_DONE >> B.log
