#!/bin/bash
# Usage: rereview.sh <name> — after a local fix in ../TE-<name>: re-review the whole branch against the previous review
# in res_<name>.txt, write the new review to res_<name>.txt, and queue the heavy job (full only without MUST-FIX).
S="C:/Users/ASUS/AppData/Local/Temp/claude/D--MyStuff-Programming-Python-AI-projects-Tensor-Engine/b27095f8-0c01-4177-b384-21e34a30292b/scratchpad"
C=/c/Users/ASUS/AppData/Roaming/npm/codex
N=$1
export PYTHONUTF8=1
PREV=$(sed -n '/=== REVIEW/,/=== heavy/p' "$S/res_$N.txt" | sed '1d;$d')
cp "$S/res_$N.txt" "$S/res_${N}_prev.txt"
cd "/d/MyStuff/Programming/Python/AI/projects/TE-$N" || exit 1
$C exec -m gpt-6.1-sol -s read-only -o "$S/rev_$N.md" "$(cat "$S/review_preamble.txt")

Review HEAD (git diff HEAD~1; git log -1 names the todo item) after a local fix round. Verify EVERY item of the previous review below by probing, then review the whole change afresh. A completion claim for unfinished work, a hypothesis restating its conclusion, or a test that cannot fail is MUST-FIX.
RESOURCE LIMIT (binding): no lake, no full suite; only single-process targeted pytest (no -n). For new or changed Lean theorems, do the adversarial statement review (docs/cloud_tasks.md, 'Statement quality bar').
Report MUST-FIX / SHOULD-FIX / NIT. Items whose only concern is breakage/compatibility are discarded.

PREVIOUS REVIEW:
$PREV" < /dev/null > "$S/rev_$N.log" 2>&1
{ echo "=== REREVIEW"; echo "=== REVIEW"; cat "$S/rev_$N.md"; echo; echo "=== heavy job queued"; } > "$S/res_$N.txt"
MODE=full; awk "/MUST-FIX/{f=1;next} /SHOULD-FIX/{f=0} f" "$S/rev_$N.md" | grep -v -i "^- *none" | grep -q "^- " && MODE=leanonly
echo "bash \"$S/heavy_job.sh\" $N $MODE" > "$S/q/$(date +%s)_$N.sh"
cat "$S/res_$N.txt"
