# P420 qwen: normaliser notes

- Counts (112 cells = 14 params x {init_std, lr, eps, wd} x {width, depth}): AGREE 110, DIFF 2, AGREE_IN_FAMILY 0,
  NA_BOTH 0, ONE_SIDED 0. No knobs on either side (engine factors empty, all multipliers 1; blind `knobs: {}`).
- DIFF: `blocks.*.attn.q_norm.weight|eps|width` and `blocks.*.attn.k_norm.weight|eps|width`: engine -1/2, blind
  chose 0 from its declared family ("-1/2 at initialisation, 0 once trained; chose 0"). First classed
  AGREE_IN_FAMILY; reclassed DIFF under the lead's revised rule (compare a blind open family by its chosen member).
  Coin 0: A = blind, B = engine.
- Schema readings: blind `init_std: "const"` for the six gains vs engine init `1` (exponent 0 on a ones init) read
  as AGREE. Blind keys `blocks.*.` matched to engine `blocks.0.`. The engine's 1-beta1 / 1-beta2 columns are not
  asked of the blind side (betas fixed) and are not compared.
- Omissions: none; both sides cover all 14 parameters.
- Blind open families whose chosen member equals the engine value: q/k scale family (a=b=0), v/o and up/down 1/L
  placement (c=0), head init (<= -1, chose -1), q/k wd criterion degenerate after QK-norm (used pre-norm output).
- Blind assumptions with no counterpart in engine/stated.txt (names only): q_norm/k_norm per-head gradients add
  coherently after training (engine: "broadcast gradient mean" at q_norm/k_norm, an O(1) upper bound on the mean);
  embedding-set stream rms Theta(1); decay criterion read at the pre-QK-norm projection output.
- Blind solver ran no experiments (paper derivation only, per its own statement).
