#!/bin/bash
# real-text batches (seeds as arguments; blocks 300-, 310-, 320-), each under the shared lock, committed after each
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2
D=results/pro_answers/kappa_trained_batch.d
for s in "$@"; do
  ${LOCK:-flock /tmp/claude-0/heavy.lock} timeout 1780 python run_batch.py --batches 1 --seed $s --rows 256 --held 256 --samples 64 --text --out runs/text >> runs/text.log 2>&1
  git -C ../../.. add -f $D/runs/text $D/runs/text.log >/dev/null 2>&1
  git -C ../../.. commit -q -m "kappa trained batch: text batch $s

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01XPxw9YcTJNYaFnKy9wrmcB" >/dev/null 2>&1
done
