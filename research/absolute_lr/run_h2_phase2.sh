#!/bin/bash
# Hypothesis 2, phase 2 (after phase 1): coordinate sweep of the class factors (embed, head, mix, mlp) x {1/4, 1/2, 2, 4}
# at each arch's best tied D, 3 seeds; then the best factor of each class jointly.
cd "$(dirname "$0")"
while pgrep -f run_h2_phase1.sh > /dev/null; do sleep 20; done
for a in dense gdn kda; do
  d=$(python -c "import analyze_h2 as h; print(h.best(h.curve(h.load('logs/h2_kappa_$a.jsonl')))[0])")
  for c in embed head mix mlp; do for m in 0.25 0.5 2 4; do echo "$a $d {\"$c\":$m}"; done; done
done | xargs -P 4 -d '\n' -n 1 sh -c 'set -- $0; python lm_sweep.py $1 --mode kappa --lrs $2 --mults "$3" --seeds 0,1,2 --out logs/h2_coord_$1.jsonl >> logs/h2_coord_$1.log 2>&1'
for a in dense gdn kda; do
  d=$(python -c "import analyze_h2 as h; print(h.best(h.curve(h.load('logs/h2_kappa_$a.jsonl')))[0])")
  j=$(python h2_joint.py $a)
  echo "$a $d $j"
done | xargs -P 3 -d '\n' -n 1 sh -c 'set -- $0; a=$1; d=$2; shift 2; python lm_sweep.py $a --mode kappa --lrs $d --mults "$*" --seeds 0,1,2 --out logs/h2_coord_$a.jsonl >> logs/h2_coord_$a.log 2>&1'
