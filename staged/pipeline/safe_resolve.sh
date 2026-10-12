#!/bin/bash
# Union-resolve conflicts only in docs/*.md; print and fail if any other file conflicts.
S="C:/Users/ASUS/AppData/Local/Temp/claude/D--MyStuff-Programming-Python-AI-projects-Tensor-Engine/b27095f8-0c01-4177-b384-21e34a30292b/scratchpad"
f=$(git diff --name-only --diff-filter=U)
[ -z "$f" ] && exit 0
docs=$(echo "$f" | grep -E '^docs/.*\.md$'); code=$(echo "$f" | grep -vE '^docs/.*\.md$')
[ -n "$docs" ] && PYTHONUTF8=1 C:/Users/ASUS/AppData/Local/Python/pythoncore-3.14-64/python.exe "$S/union.py" $docs && git add $docs
if [ -n "$code" ]; then echo "CODE CONFLICT: $code"; exit 1; fi
exit 0
