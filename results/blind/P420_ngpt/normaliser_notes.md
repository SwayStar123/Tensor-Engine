# P420 ngpt normaliser notes

Engine side: the zoo graph's frozen answer (`engine/table.txt`, `engine/factors.txt`), mapped by `author_notes.md` and
`engine/names.json`. Knobs: `SCORE_SCALE` = factor `scores` (n^-1); `ALPHA_INIT`, `ALPHA_SCALE` = L^-1 (the zoo
step's init exponent, multiplier exponent 0); `SQK_*`, `SZ_*` = 0. Reparameterised vectors' init_std is "const" on
both sides (as case.md instructs), compared literally.

Coin: 0 (rule: 1 -> A is engine), so A = blind, B = engine (`ab_key.json`).

## Counts (158 cells: 104 literal param cells, 14 knob cells, 40 invariant cells)

- AGREE 127, NA_BOTH 16, DIFF 15, ONE_SIDED 0.
- Literal DIFF (12): q/k/s_q/s_k eps width (-3/2 vs -1); alpha_attn/alpha_mlp lr, eps, wd depth; s_z eps width
  (-1/2 vs 0); ALPHA_SCALE depth (-1 vs 0).
- Invariant cells (`|invariant:<name>`, from author_notes.md: eff_init = e(X_INIT), lr_rel = e(lr) - e(X_SCALE),
  eps_rel = e(eps) - e(X_INIT) + e(X_SCALE), lr_wd = e(lr) + e(wd)): all 16 alpha invariants AGREE, so every literal
  alpha / ALPHA_SCALE DIFF lies along the reparameterisation symmetry. DIFF only for eps_rel width of s_q, s_k
  (-3/2 vs -1) and s_z (-1/2 vs 0), the same gap as their literal eps cells.

## Schema / reading

- Blind JSON parsed cleanly; all 13 params and 7 knobs present, no omissions. `wd: "n/a"` for matrices on both sides.
- The blind side's open families include its own init-vs-trained eps reading for q, k, s_q, s_k, s_z ("using init
  scales would subtract 1/2"); that alternative coincides with the engine's values. Compared its chosen (trained)
  member literally, per the brief; stated neutrally to the referee.
- author_notes.md also says the embedding's init/lr pair is fixed only up to a common factor; both sides agree on
  embed literally, so no invariant cell was added for it.

## Blind assumptions differing from `engine/stated.txt` (names only)

- eps read at trained-regime gradient scale (engine states `eps below the trained gradient`: its eps sits at an onset
  reading below the trained gradient).
- Norm reprojection O(1) for embed/head, negligible for block matrices (engine: `grown update operator: retraction`).
- Depth Theta(1/L) per block (engine: `trained depth coherence`, `normalised-stream transport`).
- Vector wd: decay and update coherent on the same coordinates (no engine counterpart by name).
- Derivation only, not numerically verified.
