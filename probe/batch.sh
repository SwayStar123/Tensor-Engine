#!/bin/bash
# usage: probe/batch.sh OUT.jsonl PAR "case opt" ...
out=$1; par=$2; shift 2
export PATH=/home/user/venv/bin:$PATH OUT=$out
cd /home/user/Tensor-Engine
printf '%s\n' "$@" | xargs -P "$par" -I{} bash -c 'set -- {}; e=/home/user/results/err/$(echo "$1-$2" | tr ":/" "__").err; timeout 3600 python -m probe.run $1 $2 2>$e | grep RESULT | sed "s/^RESULT //" >> $OUT'
