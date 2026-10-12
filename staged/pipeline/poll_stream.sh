#!/bin/bash
# Prints one line per task in tasks.txt (not yet in seen.txt) that leaves PENDING; exits after 28 min (before its Monitor expires, so no orphan races the next one).
S="C:/Users/ASUS/AppData/Local/Temp/claude/D--MyStuff-Programming-Python-AI-projects-Tensor-Engine/b27095f8-0c01-4177-b384-21e34a30292b/scratchpad"
C=/c/Users/ASUS/AppData/Roaming/npm/codex
cd "$S"; touch seen.txt
end=$((SECONDS + 1680))
while [ $SECONDS -lt $end ]; do
  while read -r id name rest; do
    grep -q "$id" seen.txt && continue
    s=$($C cloud status $id < /dev/null 2>&1 | grep -o '^\[[A-Z_]*\]' | head -1)
    if [ -n "$s" ] && [ "$s" != "[PENDING]" ]; then echo "$id $name $s"; echo "$id" >> seen.txt; fi
  done < tasks.txt
  sleep 90
done
