#!/bin/bash
while pgrep -f "drv.py out/p1.jsonl" > /dev/null; do sleep 5; done
export NT=1
python drv.py out/p5.jsonl A:2048:sign:0:0-1:0:0.2:0.005 A:1024:adam:0.01:0-1:0:0.2:0.004 A:1024:adam:1:0-1:0:0.2:0.004 > out/p5.log 2>&1
