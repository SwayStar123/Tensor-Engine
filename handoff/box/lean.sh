#!/bin/bash
# lean.sh TARGETS...: the cached Lean build from the current worktree, one of 3 slots, memory-capped
. /home/user/venv/bin/activate; . /home/user/.elan/env
export LEAN_NUM_THREADS=${LT:-3}
while [ -e /home/user/lead/SUITE_RUNNING ] && [ -z "$LEADRUN" ]; do sleep 30; done
while true; do
  for s in ${LEANSLOTS:-0 1 2}; do
    exec {fd}>/home/user/lead/locks/lean$s
    if flock -n $fd; then /home/user/lead/capped.sh telean $(command -v python) tools/lean_cache.py build "$@"; exit $?; fi
    exec {fd}>&-
  done
  sleep 15
done
