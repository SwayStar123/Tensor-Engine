#!/bin/sh
# PYTHONPATH=<repo root> sh run_f2_exec.sh : the rendered rule, then an embedding stepping 16x lower; 96 seeds
for tok in 0 -4; do
  python f2_exec.py 96 $tok 0.5 > out/f2_exec_tok$tok.json 2> out/f2_exec_tok$tok.log
  python f2_exec_an.py out/f2_exec_tok$tok.json > out/f2_exec_an_tok$tok.out
done
