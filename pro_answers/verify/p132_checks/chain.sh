#!/bin/bash
# chain.sh ARCH DATA: wait for the free optima evaluate.py needs, then run it.
a=$1; d=$2; o=$([ $d = prose ] && echo code || echo prose)
ready() { for f in results/${a}_${d}.summary.json results/${a}_${o}.summary.json results/dense_${d}.summary.json; do
  grep -q '"free"' $f 2>/dev/null || return 1; done; }
until ready; do sleep 30; done
python -W ignore evaluate.py $a $d > log_eval_${a}_${d}.txt 2>&1
echo "EVAL DONE $a $d $?"
