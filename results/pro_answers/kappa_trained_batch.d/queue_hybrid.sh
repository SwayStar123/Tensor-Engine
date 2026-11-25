#!/bin/bash
# real-text batches, one self-contained command each (`run_batch.py --text --variant V --seed S`), under the shared
# lock, committed after each.   ./queue_hybrid.sh dense:305 gdn:301 ...   (variant:seed; output runs/text[_variant])
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2
D=results/pro_answers/kappa_trained_batch.d
for job in "$@"; do
  v=${job%%:*}; s=${job##*:}; out=runs/text$([ "$v" = dense ] || echo _$v)
  ${LOCK:-flock /tmp/claude-0/heavy.lock} timeout 1780 python run_batch.py --variant $v --batches 1 --seed $s --rows 256 \
    --held 256 --samples 64 --text --out $out >> $out.log 2>&1
  git -C ../../.. add -f $D/$out $D/$out.log >/dev/null 2>&1
  git -C ../../.. commit -q -m "kappa trained batch: text batch $v $s

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01XPxw9YcTJNYaFnKy9wrmcB" >/dev/null 2>&1
done
