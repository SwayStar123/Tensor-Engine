#!/bin/bash
# The lead's serial runner: one engine job at a time. A job is queue/<case>.req (content ignored).
cd "$(dirname "$0")"
while true; do
  for req in queue/*.req; do
    [ -e "$req" ] || continue
    case=$(basename "$req" .req)
    rm -f "$req" "../P420_$case/engine/freeze.done"
    mkdir -p "../P420_$case/engine"
    ( ulimit -v 9000000; timeout 1500 python freeze.py "../P420_$case" ) > "../P420_$case/engine/freeze.log" 2>&1
    echo "exit=$? $(date -u +%H:%M:%S)" > "../P420_$case/engine/freeze.done"
  done
  sleep 2
done
