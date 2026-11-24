#!/bin/sh
# from the repo root: sh results/pro_answers/verify/HARD_crossover_demo_3.d/run_gate.sh
D=results/pro_answers/verify/HARD_crossover_demo_3.d
for r in 0.3 0.1; do
  PYTHONPATH=. python $D/gate_shipped.py $r 300 0 0.04 0.0625 0.083333 0.10 0.25 > $D/out/gate_shipped_r$r.out 2>&1
done
for r in 0.333 1.0; do    # a class scan at r / s_c: (r 0.1, s 0.3) and (r 0.3, s 0.3) or (r 0.1, s 0.1)
  PYTHONPATH=. python $D/gate_shipped.py $r 200 0 0.25 > $D/out/gate_shipped_r$r.out 2>&1
done
