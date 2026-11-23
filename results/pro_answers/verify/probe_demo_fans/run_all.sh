#!/bin/bash
# The demo-shape probe queue, run serially (one 4-thread process at a time). Outputs: out/*.json, logs/*.log.
set -u
cd "$(dirname "$0")"
run() { local tag=$1; shift; [ -f out/$tag.done ] && return; python probe.py "$@" out/$tag.json > logs/$tag.log 2>&1 && touch out/$tag.done; }
python check_trace.py 256 4096 > logs/check_trace.log 2>&1
run u256_s1 256 1 0 0 --uniform
for s in 1 2 3; do run w256_s$s 256 $s 32 0,1,2,4,8,16,32; done
for s in 1 2 3; do run w512_s$s 512 $s 16 1,8,16; done
for s in 1 2 3; do run w1024_s$s 1024 $s 16 1,8,16; done
echo ALLDONE
