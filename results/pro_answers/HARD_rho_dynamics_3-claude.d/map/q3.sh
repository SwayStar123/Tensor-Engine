#!/bin/bash
while pgrep -f q2.sh > /dev/null; do sleep 5; done
export NT=1 NO2K=1
python drv.py out/p8.jsonl S_0.75_5:256:dsign:1:0-4:0:0.2:0.004 S_4.2_5:256:dsign:10:0-4:0:0.2:0.004 > out/p8.log 2>&1
