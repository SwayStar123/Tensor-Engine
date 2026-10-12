#!/bin/bash
# Usage: localfix.sh <name> <tests-hint> — local Codex applies the review in res_<name>.txt to ../TE-<name>, squashes,
# then runs rereview.sh.
S="C:/Users/ASUS/AppData/Local/Temp/claude/D--MyStuff-Programming-Python-AI-projects-Tensor-Engine/b27095f8-0c01-4177-b384-21e34a30292b/scratchpad"
C=/c/Users/ASUS/AppData/Roaming/npm/codex
N=$1; TESTS=$2
export PYTHONUTF8=1
cd "/d/MyStuff/Programming/Python/AI/projects/TE-$N" || exit 1
$C exec -m gpt-6.1-sol -s workspace-write -o "$S/${N}_fix.md" "$(cat "$S/common_nodraft.txt")

TASK: fix in this worktree. Python: C:/Users/ASUS/AppData/Local/Python/pythoncore-3.14-64/python.exe; pytest -p no:cacheprovider --basetemp=$S/pt_${N}_<n>; single process; only targeted tests ($TESTS); no full suite, no -n, no lake. Do not commit.
Apply every MUST-FIX, SHOULD-FIX and NIT of this review; each code fix with a regression that fails on the current code. Then audit the rest of the change for the same bug classes and fix any other instance.
$(sed -n '/=== REVIEW/,/=== heavy/p' "$S/res_$N.txt" | sed '1d;$d')
Paste the targeted test summary." < /dev/null > "$S/${N}_fix.log" 2>&1
tail -4 "$S/${N}_fix.md"
git add -A && git commit -qm fix && git reset -q --soft "$(git merge-base HEAD master)" && git commit -qm "WIP $N"
bash "$S/rereview.sh" "$N"
