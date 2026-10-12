#!/bin/bash
# Usage: process_fix.sh <task_id> <name>
# Applies a fix-round cloud task onto ../TE-<name> and re-reviews against the previous review (res_<name>.txt),
# then launches a cloud review (process_cloud.sh).
S="C:/Users/ASUS/AppData/Local/Temp/claude/D--MyStuff-Programming-Python-AI-projects-Tensor-Engine/b27095f8-0c01-4177-b384-21e34a30292b/scratchpad"
ID=$1; N=$2
PREV=$(awk '/MUST-FIX/{f=1} /=== SUITE|=== LEAN/{f=0} f' "$S/res_$N.txt")
cp "$S/res_$N.txt" "$S/res_${N}_prev.txt"
cd "/d/MyStuff/Programming/Python/AI/projects/TE-$N" || exit 1
DESC="a FIX ROUND of the change on this branch (git log -1 names the todo item). The previous review is below: verify EVERY item by probing (re-run its probes), then review the whole change afresh. A smaller honest result is acceptable; a completion claim for unfinished work, a hypothesis restating its conclusion, or a test that cannot fail is MUST-FIX.

PREVIOUS REVIEW:
$PREV"
bash "$S/process_cloud.sh" "$ID" "$N" "$DESC"
