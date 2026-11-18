#!/bin/bash
# Hypothesis 2, phase 1: D sweep (all groups at D / kappa_g) and the engine's per-group lr rules at one shared base lr;
# half-octave grids, 3 seeds, 3 archs.
cd "$(dirname "$0")"
D=$(python -c "print(','.join('%.4g' % (0.025 * 2 ** (k / 2)) for k in range(-4, 5)))")
E=$(python -c "print(','.join('%.4g' % (1e-3 * 2 ** (k / 2)) for k in range(-4, 5)))")
for s in 0 1 2; do for a in gdn kda dense; do echo "$a kappa $s $D"; echo "$a engine $s $E"; done; done | \
  xargs -P 3 -n 4 sh -c 'python lm_sweep.py $0 --mode $1 --seeds $2 --lrs $3 --out logs/h2_$1_$0.jsonl >> logs/h2_$1_$0_s$2.log 2>&1'
