#!/bin/bash
# Usage: launch_master.sh <name> <model> <promptfile> — launches a Codex Cloud task on master; records it in tasks.txt.
cd "$(dirname "$0")"
S="C:/Users/ASUS/AppData/Local/Temp/claude/D--MyStuff-Programming-Python-AI-projects-Tensor-Engine/b27095f8-0c01-4177-b384-21e34a30292b/scratchpad"
C=/c/Users/ASUS/AppData/Roaming/npm/codex
ID=$($C cloud exec --env "SwayStar123/Tensor-Engine" --branch master -c "model=\"$2\"" "$(cat "$(realpath "$3")")" < /dev/null 2>&1 | grep -o 'task_e_[0-9a-f]*' | head -1)
cd "$S" && rm -f error.log
[ -n "$ID" ] || { echo "launch failed: $1"; exit 1; }
echo "$ID $1 master -" >> "$S/tasks.txt"
echo "$ID $1"
