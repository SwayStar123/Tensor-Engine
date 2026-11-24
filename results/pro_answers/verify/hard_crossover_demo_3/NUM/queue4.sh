#!/bin/bash
# Queue 4: width 256 Q0 at 1 octave (seed 1, then 2), shared-lr -1 point from round 2's C.jsonl; then task C.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for s in 1 2; do
  python3 lrsens.py 256 "$s" "0:-:0 1:-:0 1:Q0:1 1:Q0:-1 -1:Q0:1 -1:Q0:-1" >> A_w256.out 2>&1
done
python3 creaders.py 64 1 >> C_w64.out 2>&1
python3 creaders.py 256 1 >> C_w256.out 2>&1
echo "QUEUE4 DONE" >> A_w256.out
