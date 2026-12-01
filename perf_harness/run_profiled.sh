#!/bin/sh
# usage: sh perf_harness/run_profiled.sh TAG SEEDS MODEL AXIS: one part under py-spy (1 Hz, raw stacks), uploads all to R2
tag=$1; seeds=$2; model=$3; axis=$4
mkdir -p results/perf
base="results/perf/$(echo "$model" | tr ' ' '_')__${axis}"
pip install -q py-spy
PYTHONPATH=. py-spy record -r 1 -f raw -o "$base.raw" --subprocesses -- python perf_harness/release_part.py "$model" "$axis" "$base.pkl" "$seeds" > "$base.log" 2>&1
echo "EXIT $?" >> "$base.log"
for f in "$base.log" "$base.raw" "$base.pkl"; do [ -f "$f" ] && python perf_harness/r2.py put "$f" "perf-ae65z5/$tag/$(basename $f)"; done
