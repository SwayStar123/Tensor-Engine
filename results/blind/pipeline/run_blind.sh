#!/usr/bin/env bash
# One sandboxed blind run: C:/blind/<p>-<tag>/ holds only prompt.md; Codex read-only, no user config, no browser/apps.
# Usage: [BLIND_P=P170] run_blind.sh <tag> <prompt-file> <model> <effort>  ->  C:/blind/<p>-<tag>/{answer.md,log.txt}
set -u
p=$(echo "${BLIND_P:-P157}" | tr 'A-Z' 'a-z')
tag=$1 prompt=$2 model=$3 effort=$4
dir=C:/blind/$p-$tag
[ -e "$dir" ] && { echo "refusing: $dir exists"; exit 2; }
mkdir -p "$dir"
cp "$prompt" "$dir/prompt.md"
cd "$dir"
win=$(cygpath -w "$dir")
py C:/Users/ASUS/ccpool/ccpool.py run -- codex.cmd exec --ignore-user-config -s read-only --disable apps \
  --disable browser_use --disable browser_use_external --disable in_app_browser --disable browser_use_full_cdp_access \
  --skip-git-repo-check -m "$model" -c "model_reasoning_effort=\"$effort\"" -C "$win" -o "$win\answer.md" - \
  < prompt.md > log.txt 2>&1
echo "$tag exit $? $(date +%T)" >> C:/blind/$p-done.txt
