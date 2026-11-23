# vitmoe normaliser notes

Counts (276 cells = 23 params x 4 coefficients x 3 axes; no knobs on either side): AGREE 260, DIFF 7, ONE_SIDED 9,
NA_BOTH 0. (Round 1 had AGREE_IN_FAMILY 3 / DIFF 4; under the updated chosen-member rule the experts-axis eps of
router / up / down became DIFF and went to a second referee, `referee_cells_2.md` / `referee_prompt_2.md`, same key.)

Coin: `secrets.randbelow(2)` = 1, read as "A is the engine" (`ab_key.json`).

Reading choices:
- Engine table `init std` column: `0` read as "zero" (zero init); `1` read as exponent 0. For the LayerNorm gains
  (`ln1/ln2/ln_f.weight`, ones init) the engine's exponent-0 scale was recorded as "const", matching the blind
  "const" (same coefficient at every size); counted AGREE.
- Engine `-` (blocks.*.attn.k.bias lr / eps / wd, a dead parameter) recorded as "n/a (no step)". The blind side
  also says its gradient is exactly zero but still lists numbers (declared "any"); per the brief this is ONE_SIDED
  (9 cells), not reinterpreted.
- Round 1 AGREE_IN_FAMILY, now DIFF: experts-axis eps of `moe.router.weight`, `moe.up`, `moe.down`: engine -1/2, blind picks -1 but
  declares the family "between -1 and 0 (-1/2 for the steady-state sqrt(v))".
- Blind open families that contain the engine's value and agree literally anyway: q/k split (a = 1/4), head /
  router init (<= -1), v/proj depth split (b = 0).
- Multiplier column all 1 and no factors: no knob cells.
- `blocks.0.*` table names mapped to `blocks.*.*`; router's table asterisk (maximality not checked) stripped.
- No parameter omitted by either side; the blind JSON parsed without repair.

Blind assumptions differing from `engine/stated.txt` (names only): blind takes eps at the aligned trained gradient
scale with q/k eps tracking `k/sqrt(d) ~ n^-3/4` (engine: `eps below the trained gradient`, `aligned head change`);
blind "dense" k/N expert gradient share (engine: `balanced exposure`, `routed member selected every step`,
eps experts^-1/2); blind router gradient Θ(1) in width (engine: `route margin`, `router's own maximality`,
`inits held on joint rays`); blind ignores log N factors. Blind states it ran no numerical check.
