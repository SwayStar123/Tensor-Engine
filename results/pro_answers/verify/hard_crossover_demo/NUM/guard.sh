#!/bin/bash
# run "$@", kill it if its RSS exceeds 7 GB; print the peak
"$@" & pid=$!; peak=0
while kill -0 $pid 2>/dev/null; do
  rss=$(ps -o rss= --ppid $pid --pid $pid | awk '{s+=$1} END {print s+0}')
  [ "$rss" -gt "$peak" ] && peak=$rss
  if [ "$rss" -gt 7000000 ]; then kill -9 $pid; pkill -9 -P $pid; echo "KILLED at ${rss} kB"; fi
  sleep 1
done
wait $pid; echo "exit $? peak ${peak} kB"
