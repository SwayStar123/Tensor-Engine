#!/bin/bash
# each heavy run under the shared lock, <= 30 min, committed locally after each result
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2
L="flock /tmp/claude-0/heavy.lock timeout 1780"
D=results/pro_answers/kappa_trained_batch.d
commit() { git -C ../../.. add -f $D/runs >/dev/null 2>&1; git -C ../../.. commit -q -m "kappa trained batch: $1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01XPxw9YcTJNYaFnKy9wrmcB" >/dev/null 2>&1; }
prod() { for s in "$@"; do $L python run_batch.py --batches 1 --seed $s --rows 256 --held 256 --samples 64 --out runs/h256 >> runs/h256.log 2>&1; commit "batch $s"; done; }
prod 204 205
$L python validate.py --batch 2 --replicas 2 --virtual 16 --samples 1024 --out runs/val_b2.json > runs/val_b2.log 2>&1; commit "val B=2"
for s in 300 301; do $L python run_batch.py --batches 1 --seed $s --rows 256 --held 256 --samples 64 --text --out runs/text >> runs/text.log 2>&1; commit "text $s"; done
$L python validate.py --batch 4 --replicas 2 --virtual 16 --samples 1024 --out runs/val_b4.json > runs/val_b4.log 2>&1; commit "val B=4"
prod 206 207 208
