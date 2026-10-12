#!/bin/bash
# Usage: fixprompt.sh <name> <extra-instructions-file> — writes prompt_<name>.txt: ground rules, the review and local
# Lean/suite results from res_<name>.txt, and the extra instructions.
S="C:/Users/ASUS/AppData/Local/Temp/claude/D--MyStuff-Programming-Python-AI-projects-Tensor-Engine/b27095f8-0c01-4177-b384-21e34a30292b/scratchpad"
N=$1; EXTRA=$2
{
cat "$S/common_nodraft.txt"
echo "- Use subagents for independent parts of the work. Use the shared review standard: correctness, no shortcuts or silent fallbacks, generality, no bloat, terse docs."
echo "- For Lean changes: build every touched module with lake and paste the result; no sorry, standard axioms only; regenerate generated files with their generators."
echo
echo "TASK: FIX ROUND for the change on this branch (git log -1 / git diff HEAD~1 shows it). Address EVERY MUST-FIX and SHOULD-FIX of the independent review below (re-run its probes to confirm each is fixed), and fix the local Lean build / test failures listed. A smaller honest result is acceptable: if something cannot be done, remove the overclaim and say what remains open in docs/todo.md, never weaken a statement or test to pass."
echo
cat "$EXTRA"
echo
echo "REVIEW AND LOCAL RESULTS:"
sed -n '/=== REVIEW/,$p' "$S/res_$N.txt"
} > "$S/prompt_$N.txt"
wc -c "$S/prompt_$N.txt"
