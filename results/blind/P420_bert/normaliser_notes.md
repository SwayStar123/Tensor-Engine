# P420 bert: normaliser notes

Counts (208 cells = 26 params x 4 coefficients x 2 axes; no knobs on either side): AGREE 167, DIFF 35, ONE_SIDED 6,
NA_BOTH 0, AGREE_IN_FAMILY 0.

Coin: `secrets.randbelow(2)` = 0, read as "A is blind" (1 would have made A the engine). `ab_key.json`.

## Reading of the two schemas

- Engine table: `1` = exponent 0 on both axes; `0` in the init column = zero init; `-` (k.bias lr/eps/wd; lint
  "dead") = no optimizer step, recorded as `none (no optimizer step: dead parameter)` -> ONE_SIDED against the blind
  numbers. Multiplier column is 1 everywhere; the 1-beta columns are not asked and were not compared.
- LayerNorm gains: blind says `"const"`. Engine init `1` (exponent 0) counted AGREE; engine `head.norm.weight` init
  `n^-1` (the constant init rescaled) counted DIFF against `"const"` (width), AGREE on depth.
- Blind open families: q/k split (blind's member agrees with the engine on init/lr/wd; the eps exponents of the
  family, a-1 and -1/2-a for a in [0,1/2], never reach the engine's -5/4, so DIFF, not AGREE_IN_FAMILY); v/o split
  (agrees, member b=0); embedding init scale (stated as forward-degenerate but selected to n^-1 by the decoder tie;
  read as a pick, not an open family, so the engine's 0 is DIFF); LN gain wd reading (agrees for block gains, DIFF on
  head.norm where the engine has wd n^1).
- No parameter omitted by either side; the blind JSON is complete and parsed without repair.
- Solver ran one turn (~3 min) and reports it did no numerical checks.

## Blind stated assumptions that differ from `engine/stated.txt` (names only)

- Every post-norm branch (attention and FFN) carries the 1/L factor in its output weight, and block LayerNorm
  gain/bias lr carries L^-1 (engine: depth coherence policy / trained depth coherence give FFN and block norms no
  depth factor).
- Embedding init chosen by relative update lr/sigma = Theta(1) through emb_norm, decoder entries Theta(1/n)
  (engine puts the head's 1/n on head.norm instead).
- eps = typical trained gradient entry; q/k gradient read with pre-o gradient aligned with v.
- Not stated by the blind side: k.bias zero gradient (dead), uniform ids, LayerNorm uncorrelated coordinates, bounded
  centred share, spread attention, norm eps dominance beyond the sample.
