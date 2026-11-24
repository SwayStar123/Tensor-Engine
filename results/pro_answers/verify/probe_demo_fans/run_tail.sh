#!/bin/bash
# Resume after a worker restart: the width-1024 probes, then the trace check at V 1024 and the calibration at each width.
set -u
cd "$(dirname "$0")"
run() { local tag=$1; shift; [ -f out/$tag.done ] && return; python probe.py "$@" out/$tag.json > logs/$tag.log 2>&1 && touch out/$tag.done; }
for s in 1 2 3; do run w1024_s$s 1024 $s 16 1,8,16; done
python check_trace.py 256 1024 > logs/check_trace.log 2>&1
for n in 512 1024; do python calibrate.py $n > logs/calibrate_$n.log 2>&1; done
echo ALLDONE
