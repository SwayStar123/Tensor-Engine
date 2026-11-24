#!/bin/bash
# Queue 3 (step 1 octave: the 0.5-octave mixed differences are below the run-to-run jitter): w64 shared +-1, then
# Q0, M0, E corners at +-1 octave; then the diagonal (0, +-1) for Q0, M0, E.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python3 lrsens.py 64 "1 2 3" "1:-:0 -1:-:0" >> A_w64.out 2>&1
for c in Q0 M0 E; do
  python3 lrsens.py 64 "1 2 3" "1:$c:1 1:$c:-1 -1:$c:1 -1:$c:-1" >> A_w64.out 2>&1
done
for c in Q0 M0 E; do
  python3 lrsens.py 64 "1 2 3" "0:$c:1 0:$c:-1" >> A_w64.out 2>&1
done
echo "QUEUE3 DONE" >> A_w64.out
