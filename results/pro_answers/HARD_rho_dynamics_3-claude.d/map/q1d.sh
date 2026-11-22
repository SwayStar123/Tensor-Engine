#!/bin/bash
while pgrep -f "drv.py out/p5.jsonl" > /dev/null; do sleep 5; done
export NT=1 NO2K=1
python drv.py out/p5.jsonl A:2048:sign:0:3-3:0:0.2:0.005 > out/p5b.log 2>&1
python drv.py out/p6.jsonl E:1024:sign:0:1-1:0.04:0.16:0.004 E:1024:sign:0:3-3:0.04:0.16:0.004 > out/p6.log 2>&1
