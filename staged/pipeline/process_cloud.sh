#!/bin/bash
# Usage: process_cloud.sh <task_id> <name> <description> — applies a cloud task into ../TE-<name>,
# and launches a cloud review (collect with collect_review.sh).
S="C:/Users/ASUS/AppData/Local/Temp/claude/D--MyStuff-Programming-Python-AI-projects-Tensor-Engine/b27095f8-0c01-4177-b384-21e34a30292b/scratchpad"
C=/c/Users/ASUS/AppData/Roaming/npm/codex
PY=C:/Users/ASUS/AppData/Local/Python/pythoncore-3.14-64/python.exe
ID=$1; N=$2; DESC=$3
P=/d/MyStuff/Programming/Python/AI/projects
export PYTHONUTF8=1
until mkdir "$S/apply.lock" 2>/dev/null; do sleep 20; done   # one apply at a time
trap 'rmdir "$S/apply.lock"' EXIT
{
cd "$P/Tensor Engine" || exit 1
[ -d "$P/TE-$N" ] || git worktree add -q -b "w-$N" "../TE-$N" master
cd "$P/TE-$N" || exit 1
$C cloud apply "$ID" < /dev/null 2>&1 | tail -1
rm -f error.log
git add -A && git commit -qm "WIP $N"
git reset -q --soft "$(git merge-base HEAD master)" && git commit -qm "WIP $N"
git diff --stat HEAD~1 | tail -1
git diff --name-only HEAD~1 | grep -q '^formal/' && echo "NOTE: touches formal/ (needs a Lean build)"
} > "$S/res_$N.txt" 2>&1
cat "$S/res_$N.txt"
bash "$S/cloud_review.sh" "$N" "$DESC"
