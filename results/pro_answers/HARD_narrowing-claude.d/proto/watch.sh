#!/bin/bash
# run a command, kill it if its RSS exceeds $1 kB
limit=$1; shift
"$@" &
pid=$!
peak=0
while kill -0 $pid 2>/dev/null; do
  rss=$(awk '/VmRSS/{print $2}' /proc/$pid/status 2>/dev/null || echo 0)
  [ "${rss:-0}" -gt "$peak" ] && peak=$rss
  if [ "${rss:-0}" -gt "$limit" ]; then kill -9 $pid; echo "KILLED at RSS ${rss} kB"; break; fi
  sleep 1
done
wait $pid 2>/dev/null
echo "peak RSS kB $peak"
