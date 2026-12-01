#!/bin/sh
# usage: sh perf_harness/run_parts.sh TAG SEEDS "MODEL" AXIS [AXIS...]  (from the repo root; uploads to R2 perf-ae65z5/TAG/)
set -u
tag=$1; seeds=$2; model=$3; shift 3
mkdir -p results/perf
for axis in "$@"; do
  base="results/perf/$(echo "$model" | tr ' ' '_')__${axis}"
  PYTHONPATH=. python perf_harness/release_part.py "$model" "$axis" "$base.pkl" "$seeds" > "$base.log" 2>&1
  echo "EXIT $?" >> "$base.log"
  tail -2 "$base.log"
  python perf_harness/r2.py put "$base.log" "perf-ae65z5/$tag/$(basename $base).log"
  [ -f "$base.pkl" ] && python perf_harness/r2.py put "$base.pkl" "perf-ae65z5/$tag/$(basename $base).pkl"
done
