#!/bin/bash
# Re-ordered queue (after the w64 Q0 block): w64 M0; w256 centre + Q0 (seeds 1 2); w64 E; w64 Q0 at 1 octave + shared +-1 (S2 request).
cd "$(dirname "$0")"
while pgrep -f "lrsens.py 64" >/dev/null; do sleep 5; done
./runA.sh 64 "1 2 3" "M0"
./runA.sh 256 "1 2" "Q0"
./runA.sh 64 "1 2 3" "E"
./runA.sh 64 "1 2 3" "Q0" 1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python3 lrsens.py 64 "1 2 3" "1:-:0 -1:-:0" >> A_w64.out 2>&1
echo "QUEUE2 DONE" >> A_w64.out
