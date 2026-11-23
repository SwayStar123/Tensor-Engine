#!/bin/bash
# Lead's checkpoint: stage the blind record (results/ is gitignored), never caches or the queue; commit; push.
cd "$(dirname "$0")/../../.."
git add -f results/blind
git ls-files results/blind | grep -E "__pycache__|P420_pipeline/queue/|runner.log" | xargs -r git rm -q --cached
git commit -q -m "P420: ${1:-in-progress case artefacts}

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_017usgYoBYt5UZTeKdvb7Evn" && git push -q origin cl-blind-w6 2>&1 | tail -1
git status --short | head -3
