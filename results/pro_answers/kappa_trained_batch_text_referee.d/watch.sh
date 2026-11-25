#!/bin/bash
# run "$@" with a 5 GB RSS watchdog
"$@" & pid=$!
while kill -0 $pid 2>/dev/null; do
  rss=$(ps -o rss= --ppid $pid --pid $pid | awk '{s+=$1} END {print s+0}')
  if [ "$rss" -gt 5200000 ]; then echo "WATCHDOG kill rss=$rss"; kill -9 $pid; fi
  sleep 3
done
wait $pid
