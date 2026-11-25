#!/bin/bash
# guard.sh SECONDS LOG cmd...: run cmd (output to LOG), killed above 4000 MB RSS or after SECONDS
limit=$1; log=$2; shift 2
"$@" > "$log" 2>&1 &
pid=$!; start=$SECONDS
while kill -0 $pid 2>/dev/null; do
  rss=$(awk '/VmRSS/{print int($2/1024)}' /proc/$pid/status 2>/dev/null)
  if [ "${rss:-0}" -gt 4000 ]; then kill -9 $pid; echo "GUARD: killed at ${rss} MB RSS" >> "$log"; fi
  if [ $((SECONDS - start)) -gt "$limit" ]; then kill -9 $pid; echo "GUARD: killed after ${limit}s" >> "$log"; fi
  sleep 2
done
wait $pid; echo "exit $?" >> "$log"
