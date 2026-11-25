#!/bin/bash
# The runs behind kappa_tok_jvp.md, one heavy process at a time (2 torch threads each).
cd /home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d
python engine_check.py rows 512 12 64 0.1 > engine_rows_512_12_64_0.1.log 2>&1
python engine_check.py limit 512 12 2048 > limit_512_12_2048.log 2>&1
python patterns.py 2048 0 0 64 > patterns.log 2>&1
python other.py double 4096 > double.log 2>&1
python other.py 10 2048 1 > other_1.log 2>&1
python engine_check.py rows 512 12 64 0.0 > engine_rows_512_12_64_0.0.log 2>&1
for n in 128 256 512; do python decay_check.py $n 24 50304 >> decay_check.log 2>&1; done
echo QUEUE DONE >> queue.done
