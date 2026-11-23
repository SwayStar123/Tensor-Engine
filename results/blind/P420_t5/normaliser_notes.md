# t5 normaliser notes

Counts (208 cells = 26 params x 4 coefficients x 2 axes, no knobs), under the chosen-member rule: AGREE 155,
DIFF 53, AGREE_IN_FAMILY 0, ONE_SIDED 0, NA_BOTH 0. Coin = 0, so A = blind, B = engine.

## Round 2 re-marking

Under the updated NORMALISER.md rule, a blind open family is compared by its chosen member. The 21 round-1
AGREE_IN_FAMILY cells are now DIFF. Each keeps a `blind_family_contains_engine` note in normalised.json; round 1's
file is not kept in the case directory.

The round-1 counts below were miscounted. The correct split is 6 cross q/k cells (not 7) and 15 eps cells (not 14):
- q/k eps width: 4 cells;
- position-bias eps width: 2 cells;
- `encoder.final_norm` eps depth: 1 cell;
- encoder block eps depth: 8 cells.

Round 2 refereed the 9 encoder eps-depth cells (`referee_cells_2.md`). These are not refereed:
- the 4 q/k eps width cells, the same question round 1 judged as CONVENTION in group 2;
- the 6 cross q/k init/lr/wd width cells, which round 1 showed as group-2 context and called the exact q/k exchange;
- the 2 position-bias eps width cells.

Round-1 text follows.

## Readings

- Blind `init_std: "const"` for the RMS-norm gains is read as exponent 0 on both axes (the prompt defines "const" as
  "it keeps that init"). The engine's table gives these gains an init-scale exponent (0 except
  `decoder.final_norm.weight`, n^-1/2), so `decoder.final_norm.weight:init_std:width` is DIFF.
- Engine values: table.txt columns init std / lr / eps / wd. The multiplier column is 1 everywhere, so there are no
  knobs and the blind answer gave `"knobs": {}`. Block-0 rows map to the blind `*` keys.
- AGREE_IN_FAMILY, all from the blind "open" list:
  - 7 cells (width init_std/lr/wd of cross_attn.q and cross_attn.k) are the blind q/k split family at a = 0,
    checked jointly for the pair. Neither the cross q nor the cross k eps cell fits a = 0. The cross q eps cell is
    DIFF. The cross k eps cell (-1/2) agrees literally.
  - 14 eps cells fall in the blind's "eps at init vs aligned" item, where the blind lists two values and picks the
    aligned one:
    - q/k eps width -1 (encoder and decoder self-attention);
    - position-bias eps width -1/2;
    - `encoder.final_norm` eps depth -1/2;
    - every encoder block tensor's eps depth (the aligned value - 1/2).

    In each of these cells the engine's value is the blind's "at initialisation" member. The rule makes them
    AGREE_IN_FAMILY, but this is a regime choice, not a symmetry. The lead may want them refereed.
- Referee grouping follows the engine's undetermined.txt exchange families:
  - group 1 is the width family `shared.weight` <-> `decoder.final_norm.weight`, whose competitors include every o /
    ff.wo init;
  - group 2 joins the cross_attn_norm <-> cross q and cross q <-> cross k width families;
  - group 3 is the two position-bias eps depth cells, which belong to no engine family.

  The engine's depth/width norm-gain <-> v families (encoder attn_norm/attn.v, decoder self_attn_norm/self_attn.v)
  have no DIFF cells.

## Omissions

None. Both sides cover all 26 parameters, and the blind JSON parsed without repair.

## Blind assumptions with no matching or differing engine entry (stated.txt names)

- eps sized at the aligned (trained) gradient. Engine counterparts: "eps below the trained gradient", "attainment
  step undetermined".
- Block updates add coherently across L. Engine counterparts: "depth coherence policy", "trained depth coherence".
- Weight-decay criterion giving wd = -(lr exponent). Engine counterpart: "grown update operator: decay".
- Raw residual stream Theta(n^-1/2), with "hidden Theta(1)" read as post-norm. No engine counterpart.
- Position-bias base std user-tuned at exponent 0, not the source's d_model^-1/2. No engine counterpart.
