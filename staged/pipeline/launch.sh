#!/bin/bash
# Usage: launch.sh <name> <tag> <model> <promptfile> — pushes ../TE-<name> HEAD as branch <tag>-<name>-<HHMM>,
# launches a Codex Cloud task on it and records it in tasks.txt.
S="C:/Users/ASUS/AppData/Local/Temp/claude/D--MyStuff-Programming-Python-AI-projects-Tensor-Engine/b27095f8-0c01-4177-b384-21e34a30292b/scratchpad"
C=/c/Users/ASUS/AppData/Roaming/npm/codex
N=$1; TAG=$2; MODEL=$3; PROMPT=$(realpath "$4")
B="$TAG-$N-$(date +%H%M)b"
cd "/d/MyStuff/Programming/Python/AI/projects/TE-$N" || exit 1
git push -q origin "HEAD:refs/heads/$B" || exit 1
ID=$($C cloud exec --env "SwayStar123/Tensor-Engine" --branch "$B" -c "model=\"$MODEL\"" "$(cat "$PROMPT")" < /dev/null 2>&1 | grep -o 'task_e_[0-9a-f]*' | head -1)
[ -n "$ID" ] || { echo "launch failed: $N"; exit 1; }
echo "$ID $N-$TAG $B TE-$N" >> "$S/tasks.txt"
echo "$ID $B"
