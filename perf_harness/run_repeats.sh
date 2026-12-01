#!/bin/sh
# usage: sh perf_harness/run_repeats.sh MODEL AXIS  (repo root; uploads the tsv to R2 perf-ae65z5/repeats/ every 10 min)
model=$1; axis=$2
mkdir -p results/perf
out="results/perf/repeats_$(echo "$model" | tr ' ' '_')__${axis}.tsv"
PYTHONPATH=. python perf_harness/own_repeats.py "$model" "$axis" "$out" > "$out.log" 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  sleep 600
  [ -f "$out" ] && python perf_harness/r2.py put "$out" "perf-ae65z5/repeats/$(basename $out)"
done
echo "EXIT" >> "$out.log"
python perf_harness/r2.py put "$out" "perf-ae65z5/repeats/$(basename $out)"
python perf_harness/r2.py put "$out.log" "perf-ae65z5/repeats/$(basename $out).log"
