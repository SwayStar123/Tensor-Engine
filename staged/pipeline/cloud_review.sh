#!/bin/bash
# Usage: cloud_review.sh <name> <description> [prev-review-file] — pushes ../TE-<name> HEAD as rv-<name>-HHMMb and
# launches a Codex Cloud review that writes REVIEW.md; records "<id> <name>-review" in tasks.txt (collect_review.sh).
S="C:/Users/ASUS/AppData/Local/Temp/claude/D--MyStuff-Programming-Python-AI-projects-Tensor-Engine/b27095f8-0c01-4177-b384-21e34a30292b/scratchpad"
C=/c/Users/ASUS/AppData/Roaming/npm/codex
N=$1; DESC=$2; PREV=${3:+$(realpath "$3")}
B="rv-$N-$(date +%H%M)b"
cd "/d/MyStuff/Programming/Python/AI/projects/TE-$N" || exit 1
git push -q origin "HEAD:refs/heads/$B" || exit 1
PROMPT="$(cat "$S/review_preamble_cloud.txt")

Review HEAD (git diff HEAD~1; git log -1 names the todo item): $DESC
Do not run lake or the full suite. For new or changed Lean theorems, do the adversarial statement review (docs/cloud_tasks.md, 'Statement quality bar').
Report MUST-FIX / SHOULD-FIX / NIT. MUST-FIX is for correctness bugs, silent fallbacks, tests that do not test what they claim, special cases violating CLAUDE.md, claims of completion for unfinished work, or regressions vs master. Items whose only concern is breakage/compatibility are discarded."
[ -n "$PREV" ] && PROMPT="$PROMPT

This is a re-review after a fix round: verify EVERY item of the previous review below by probing, then review the whole change afresh.
PREVIOUS REVIEW:
$(cat "$PREV")"
ID=$($C cloud exec --env "SwayStar123/Tensor-Engine" --branch "$B" -c 'model="gpt-6.1-sol"' "$PROMPT" < /dev/null 2>&1 | grep -o 'task_e_[0-9a-f]*' | head -1)
[ -n "$ID" ] || { echo "review launch failed: $N"; exit 1; }
echo "$ID $N-review $B TE-$N" >> "$S/tasks.txt"
echo "$ID $N-review"
