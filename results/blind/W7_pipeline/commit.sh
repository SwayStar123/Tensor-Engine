#!/bin/bash
# Lead's checkpoint: stage the blind record (results/ is gitignored), never caches or the queue; commit; push.
cd "$(dirname "$0")/../../.."
git add -f results/blind
git ls-files results/blind | grep -E "__pycache__|W7_pipeline/queue/|runner.*log" | xargs -r git rm -q --cached
git commit -q -m "W7: ${1:-in-progress case artefacts}

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01XPxw9bBE6CRagf67MCurz4"
for target in claude/tensor-engine-blind-w7-96hqg5 cl-blind-w7; do
  git push -q origin "HEAD:refs/heads/$target" 2>&1 | tail -1
done
git status --short | head -3
