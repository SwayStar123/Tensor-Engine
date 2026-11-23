# P420 mamba: normaliser notes

- Counts (112 cells = 14 params x {init_std, lr, eps, wd} x {width, depth}; no knobs on either side):
  AGREE 107, DIFF 5, NA_BOTH 0, ONE_SIDED 0.
- DIFF (all eps along width, refereed as one linked group):
  `blocks.*.mixer.{dt_in.weight, dt_proj.weight, dt_proj.bias}|eps|width` engine -2, blind -1;
  `blocks.*.mixer.{B_proj.weight, C_proj.weight}|eps|width` engine -1, blind 0.
  The blind `open` list declares exactly this family (trained value minus c, c in [0, 1]; picked c = 0, the trained
  regime); c = 1 equals the engine's values. Compared by the chosen member, so DIFF. Related engine statement:
  `engine/stated.txt` "eps below the trained gradient" (engine sizes eps at an onset reading and states eps then falls
  relative to the trained gradient along width).
- Engine report crash: `engine/undetermined.error.txt` records `derivation.undetermined` failing
  (`ValueError: cannot capture final desiderata: variables absent from solver call: ...in_proj.weight...`). Ignored for
  normalisation as instructed; the engine therefore has no undetermined / open list to compare against the blind
  `open` families. The table itself is complete.
- Schema readings: engine table init `1` read as exponent 0; blind `"const"` (norm gains, `D`, `dt_proj.bias`,
  `norm_f`) against engine 0 read as AGREE (P420 precedent); `conv_bias` init `0` in the table read as zero init, matching
  blind `"zero"`. In referee_cells.md the agreeing `dt_proj.bias` init row is shown as "const init" on both sides so the
  format carries no cue. Blind `blocks.*.` keys matched to engine `blocks.0.`. Engine 1-beta1 / 1-beta2 columns not
  asked of the blind side, not compared. Blind `knobs: {}` matches the engine's empty factors.
- Omissions: none; both sides cover all 14 parameters.
- Blind open families whose chosen member equals the engine value: head / B_proj / C_proj init (<= -1, picked -1);
  out_proj init (<= n^-1/2 L^-1, picked equality); dt_in / dt_proj.weight rescaling (a = 0; engine lint lists the same
  gauge, plus B_proj x c / C_proj x c^-1, in_proj / norm gain, head / norm_f, and an out_proj / embedding / C_proj / D
  rescaling); wd on zero/const vectors (0, 0).
- Blind assumptions without a direct counterpart in `engine/stated.txt` (names only): eps and wd set from the trained
  (aligned) regime (engine: "eps below the trained gradient", "attainment step undetermined"); B, C treated as
  logit-like with the scan state vanishing at init; RMSNorm eps negligible (engine: "norm eps dominance" states the
  converse premise, eps below the normalising moment). The blind solver ran no experiments (its own statement).
- Coin: `secrets.randbelow(2)` = 1, read as A = engine.
