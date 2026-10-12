#!/bin/bash
# Usage: collect_review.sh <task_id> <name> — reads REVIEW.md from a finished cloud review into rev_<name>.md, appends it
# to res_<name>.txt and queues the full heavy job unless there is a MUST-FIX.
S="C:/Users/ASUS/AppData/Local/Temp/claude/D--MyStuff-Programming-Python-AI-projects-Tensor-Engine/b27095f8-0c01-4177-b384-21e34a30292b/scratchpad"
C=/c/Users/ASUS/AppData/Roaming/npm/codex
ID=$1; N=$2
$C cloud diff "$ID" < /dev/null 2>/dev/null | awk '/^diff --git/{f=($0 ~ /REVIEW\.md/);next} f && /^\+\+\+/{next} f && /^\+/{print substr($0,2)}' > "$S/rev_$N.md"
[ -s "$S/rev_$N.md" ] || { echo "no REVIEW.md in $ID"; exit 1; }
{ echo "=== REVIEW"; cat "$S/rev_$N.md"; } >> "$S/res_$N.txt"
if awk "/MUST-FIX/{f=1;next} /SHOULD-FIX/{f=0} f" "$S/rev_$N.md" | grep -v -i "^[-0-9.]* *none" | grep -q "^ *\(-\|[0-9]\+\.\) "; then
  { echo; echo "=== MUST-FIX: no job queued (fix round next)"; } >> "$S/res_$N.txt"
else
  echo "bash \"$S/heavy_job.sh\" $N full" > "$S/q/$(date +%s)_$N.sh"
  { echo; echo "=== heavy job queued (full)"; } >> "$S/res_$N.txt"
fi
cat "$S/rev_$N.md"
