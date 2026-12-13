#!/bin/bash
# Shared test runner: one of 4 slots, 2 xdist workers, own basetemp, in a memory-capped slice. Usage: t.sh <pytest args>
. /home/user/venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
mkdir -p /home/user/lead/locks /home/user/tmp
PY=$(command -v python)
while [ -e /home/user/lead/SUITE_RUNNING ] && [ -z "$LEADRUN" ]; do sleep 30; done
while true; do
  for s in ${TSLOTS:-1 2 3 4 5}; do
    exec {fd}>/home/user/lead/locks/slot$s
    if flock -n $fd; then
      bt=$(mktemp -d /home/user/tmp/bt.XXXX)
      echo "[t.sh] slot $s, basetemp $bt" >&2
      /home/user/lead/capped.sh tetests $PY -m pytest -n ${TW:-2} --dist loadfile --basetemp="$bt" -p no:cacheprovider "$@"
      rc=$?
      rm -rf "$bt"
      exit $rc
    fi
    exec {fd}>&-
  done
  sleep 20
done
