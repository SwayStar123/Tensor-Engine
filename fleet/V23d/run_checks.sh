#!/bin/sh
# The agreed rule (blind = engine) per model and optimizer: {layer: [init exponent, lr exponent]}
set -e
cd "$(dirname "$0")"
spec() {  # $1 = model, $2 = in-lr, $3 = hidden-lr, $4 = readout-lr
  r="\"fc1\":[0,$2],\"fc2\":[-0.5,$3],\"head\":[-1,$4]"
  [ "$1" = GAT ] && r="$r,\"att_src\":[-1,$4],\"att_dst\":[-1,$4]"
  echo "{$r}"
}
for m in GCN GAT; do
  python coord_check.py $m SGD "$(spec $m 1 0 -1)" &
  python coord_check.py $m AdamW "$(spec $m 0 -1 -1)" &
  python coord_check.py $m sign "$(spec $m 0 -1 -1)" &
  python coord_check.py $m Muon "$(spec $m 0.5 0 -0.5)" &
done
wait
# planted fault (the check's power): AdamW with SP's hidden lr n^0 in place of n^-1
python coord_check.py GCN AdamW "$(spec GCN 0 0 -1)" > coord_plant.json
