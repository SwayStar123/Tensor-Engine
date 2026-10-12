#!/bin/bash
# Print and exit when any task listed in tasks.txt (not yet in seen.txt) is no longer PENDING.
S="C:/Users/ASUS/AppData/Local/Temp/claude/D--MyStuff-Programming-Python-AI-projects-Tensor-Engine/b27095f8-0c01-4177-b384-21e34a30292b/scratchpad"
C=/c/Users/ASUS/AppData/Roaming/npm/codex
cd "$S"; touch seen.txt
for i in $(seq 1 300); do
  while read -r id name rest; do
    grep -q "$id" seen.txt && continue
    s=$($C cloud status $id < /dev/null 2>&1 | grep -o '^\[[A-Z_]*\]' | head -1)
    if [ -n "$s" ] && [ "$s" != "[PENDING]" ]; then echo "$id $name $s"; echo "$id" >> seen.txt; found=1; fi
  done < tasks.txt
  [ -n "$found" ] && exit 0
  sleep 120
done
