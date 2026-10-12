#!/bin/bash
# Usage: merge.sh <name> <commit title> — rebase w-<name> onto master, squash-merge with explicit paths, push, clean up.
N=$1; MSG=$2
P=/d/MyStuff/Programming/Python/AI/projects
cd "$P/TE-$N" || exit 1
git rebase -q master || { echo "REBASE CONFLICT in TE-$N"; git status --short | grep -E '^(UU|AA|DU|UD)'; exit 1; }
FILES=$(git diff --name-only master HEAD)
cd "$P/Tensor Engine" || exit 1
git merge --squash -q "w-$N" 2>&1 | grep -v "not updating HEAD"
git commit -q -m "$MSG

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $FILES || { echo "COMMIT FAILED"; exit 1; }
git push -q origin master || exit 1
git log --oneline -1
[ -d "$P/TE-$N/formal/.lake/packages" ] && cmd //c rmdir "D:\MyStuff\Programming\Python\AI\projects\TE-$N\formal\.lake\packages"
R=$(powershell -NoProfile -Command "@(Get-ChildItem 'D:/MyStuff/Programming/Python/AI/projects/TE-$N' -Recurse -Force -Attributes ReparsePoint -ErrorAction SilentlyContinue).Count" | tr -d '\r')
[ "$R" = "0" ] || { echo "TE-$N still contains $R reparse points: not removing"; exit 1; }
git worktree remove --force "../TE-$N" && git branch -D -q "w-$N"
git status --short | head -5
