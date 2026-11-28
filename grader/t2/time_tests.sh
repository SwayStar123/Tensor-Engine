#!/usr/bin/env bash
# 3 rounds x 2 tests; each round runs master and the three t2 branches concurrently (4 cores, 1 torch thread each,
# start order rotated). Wall seconds of each pytest call recorded from --durations.
OUT=/home/user/grader/t2/test_times.txt; : > $OUT
TESTS=("tests/test_tp_kappa_architecture.py::test_a_jacobian_only_rescale_scales_kappa_by_its_power[sgd]"
       "tests/test_tp_kappa_rescale_adam.py::test_a_jacobian_only_rescale_scales_kappa_by_its_power[adam]")
ORDERS=("master t2-codex t2-agy t2-opus" "t2-opus master t2-codex t2-agy" "t2-agy t2-opus master t2-codex")
for r in 0 1 2; do for t in "${TESTS[@]}"; do
  for b in ${ORDERS[$r]}; do
    (cd /home/user/wt/$b && OMP_NUM_THREADS=1 python -m pytest -p no:cacheprovider -q --durations=1 "$t" \
       > /home/user/grader/t2/time_${b}_r${r}_${t##*[}.log 2>&1
     echo "$b round$((r+1)) ${t##*::} $(grep -E '^[0-9.]+s call' /home/user/grader/t2/time_${b}_r${r}_${t##*[}.log | awk '{print $1}') $(tail -1 /home/user/grader/t2/time_${b}_r${r}_${t##*[}.log)" >> $OUT) &
  done; wait
done; done
echo DONE >> $OUT
