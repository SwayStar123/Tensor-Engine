#!/bin/bash
while ! grep -q "A:1024:sign:0:0-4:0:0.2:0.002 4" out/p1.log; do sleep 5; done
pkill -f "drv.py out/p1.jsonl"
export NT=1 NO2K=1
python drv.py out/p5.jsonl A:2048:sign:0:0-1:0:0.2:0.005 > out/p5.log 2>&1
python drv.py out/p6.jsonl E:1024:sign:0:0-1:0.02:0.18:0.004 > out/p6.log 2>&1
python drv.py out/p7.jsonl A:1024:adam:1:0-1:0:0.2:0.004 A:1024:adam:0.01:0-1:0:0.2:0.004 > out/p7.log 2>&1
