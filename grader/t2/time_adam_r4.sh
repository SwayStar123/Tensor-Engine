#!/usr/bin/env bash
# Extra adam round in pairs (4 concurrent adam runs exceed the 15 GB VM and were OOM-killed).
OUT=/home/user/grader/t2/test_times.txt
t="tests/test_tp_kappa_rescale_adam.py::test_a_jacobian_only_rescale_scales_kappa_by_its_power[adam]"
for pair in "t2-codex master" "t2-agy t2-opus"; do
  for b in $pair; do
    (cd /home/user/wt/$b && OMP_NUM_THREADS=1 python -m pytest -p no:cacheprovider -q --durations=1 "$t" > /home/user/grader/t2/time_${b}_r3_adam.log 2>&1
     echo "$b round4(pairs) ${t##*::} $(grep -E '^[0-9.]+s call' /home/user/grader/t2/time_${b}_r3_adam.log | awk '{print $1}') $(tail -1 /home/user/grader/t2/time_${b}_r3_adam.log)" >> $OUT) &
  done; wait
done; echo DONE4 >> $OUT
