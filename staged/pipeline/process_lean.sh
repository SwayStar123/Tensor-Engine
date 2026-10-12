#!/bin/bash
# Usage: process_lean.sh <task_id> <name> <one-line description for the reviewer>
# Like process.sh, for tasks touching formal/: worktree with a packages junction and a copied build;
# then queues the Lean build + suite for heavy_runner.sh (heavy_job.sh).
S="C:/Users/ASUS/AppData/Local/Temp/claude/D--MyStuff-Programming-Python-AI-projects-Tensor-Engine/b27095f8-0c01-4177-b384-21e34a30292b/scratchpad"
C=/c/Users/ASUS/AppData/Roaming/npm/codex
PY=C:/Users/ASUS/AppData/Local/Python/pythoncore-3.14-64/python.exe
ID=$1; N=$2; DESC=$3
P=/d/MyStuff/Programming/Python/AI/projects
OUT="$S/res_$N.txt"
export PYTHONUTF8=1
{
cd "$P/Tensor Engine" || exit 1
[ -d "$P/TE-$N" ] || git worktree add -q -b "w-$N" "../TE-$N" master
if [ ! -e "$P/TE-$N/formal/.lake/packages" ]; then
  powershell -NoProfile -Command "\$w='D:\MyStuff\Programming\Python\AI\projects\TE-$N\formal\.lake'; \$m='D:\MyStuff\Programming\Python\AI\projects\Tensor Engine\formal\.lake'; New-Item -ItemType Directory -Force \$w | Out-Null; New-Item -ItemType Junction -Path \"\$w\packages\" -Target \"\$m\packages\" | Out-Null; 'link: ' + (Get-Item \"\$w\packages\").LinkType"
fi
cd "$P/TE-$N" || exit 1
$C cloud apply "$ID" < /dev/null 2>&1 | tail -1
rm -f error.log
git add -A && git commit -qm "WIP $N"
git reset -q --soft "$(git merge-base HEAD master)" && git commit -qm "WIP $N"
git diff --stat HEAD~1 | tail -1
$PY tools/behaviour_dump.py derivation > "$S/der_$N.txt" 2>/dev/null
echo "derivation golden diff lines: $(diff <(tr -d '\r' < tests/golden/derivation.txt) <(tr -d '\r' < "$S/der_$N.txt") | wc -l)"
$C exec -m gpt-6.1-sol -s read-only -o "$S/rev_$N.md" "$(cat "$S/review_preamble.txt")

Review HEAD (git diff HEAD~1): $DESC
RESOURCE LIMIT (binding): do not run lake or the full suite; only single-process targeted pytest (no -n).
Also do the adversarial statement review for every new or changed Lean theorem (docs/cloud_tasks.md, 'Statement quality bar'): what it bounds, which hypotheses could fail at Gaussian init, whether witnesses are nondegenerate, whether any hypothesis restates the conclusion, and whether it is tied to the shipped engine through tensor_engine/claims/.
Report MUST-FIX / SHOULD-FIX / NIT. Items whose only concern is breakage/compatibility are discarded." < /dev/null > "$S/rev_$N.log" 2>&1
echo "=== REVIEW"; cat "$S/rev_$N.md"
} > "$OUT" 2>&1
MODE=full; awk "/MUST-FIX/{f=1;next} /SHOULD-FIX/{f=0} f" "$S/rev_$N.md" | grep -v -i "^- *none" | grep -q "^- " && MODE=leanonly
echo "bash \"$S/heavy_job.sh\" $N $MODE" > "$S/q/$(date +%s)_$N.sh"
{ echo; echo "=== heavy job queued"; } >> "$OUT"
cat "$OUT"
