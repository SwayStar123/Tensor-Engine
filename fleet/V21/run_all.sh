#!/bin/sh
# usage: fleet/V21/run_all.sh OUTDIR   (4 graphs at a time)
out=$1
mkdir -p "$out"
printf '%s\n' MlpSgd MlpAdam MlpMuon MlpPositionsAdam TransformerAdam DeepTransformerAdam AttentionScaledAdam \
  DeepTiedAdam PrenormTanhHalfSgd GptAdam |
  xargs -P 4 -I{} sh -c "python -W ignore fleet/V21/coincidence.py {} $out/{}.json > $out/{}.log 2>&1; echo {} \$?"
