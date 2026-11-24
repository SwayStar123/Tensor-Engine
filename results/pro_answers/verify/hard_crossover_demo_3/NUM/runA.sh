#!/bin/bash
# Resumable queue for task A (finished rows are skipped). Usage: runA.sh WIDTH "SEEDS" "CLASSES" [STEP]
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
W=$1; SEEDS=$2; CLS=$3; H=${4:-0.5}; M=-$H
python3 lrsens.py $W "$SEEDS" "0:-:0" >> A_w$W.out 2>&1
for c in $CLS; do
  python3 lrsens.py $W "$SEEDS" "$H:$c:$H $H:$c:$M $M:$c:$H $M:$c:$M" >> A_w$W.out 2>&1
done
echo "QUEUE DONE $W $CLS" >> A_w$W.out
