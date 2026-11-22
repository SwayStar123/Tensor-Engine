#!/bin/bash
# waits for the E:256 sign job, replaces the rest of the first chain
while ! grep -q "E:256:sign:0:0-7:0:0.2:0.002 7" out/p2.log; do sleep 5; done
pkill -f "drv.py out/p2.jsonl"
export NT=1
for T in 2 5; do
python p1.py out/b1.jsonl 256 0-7 $T 0.3 $([ $T = 2 ] && echo 40 || echo 120) 0.02 0.5 256
python p1.py out/b1.jsonl 1024 0-5 $T 0.3 $([ $T = 2 ] && echo 40 || echo 120) 0.02 0.5 256
python p1.py out/b1.jsonl 4096 0-2 $T 0.3 $([ $T = 2 ] && echo 40 || echo 100) 0.02 0.5 64
done > out/b1.log 2>&1
python drv.py out/p3.jsonl A:256:dsign:0.01:0-4:0:0.2:0.004 A:256:dsign:1:0-4:0:0.2:0.004 A:256:dsign:10:0-4:0:0.2:0.004 A:256:adam:0.01:0-4:0:0.2:0.004 A:256:adam:1:0-4:0:0.2:0.004 A:256:adam:10:0-4:0:0.2:0.004 > out/p3.log 2>&1
J=""
for e in 0.03 0.1 0.3 1; do for T in 2 3 5 10; do [ "$e:$T" = "0.3:5" ] || J="$J S_${e}_${T}:256:sign:0:0-3:0:0.2:0.004"; done; done
python drv.py out/p4.jsonl $J > out/p4.log 2>&1
