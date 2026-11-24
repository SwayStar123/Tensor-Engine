# dit normaliser notes

- Counts: AGREE 301, NA_BOTH 15 (pos_embed, untrained), DIFF 14, ONE_SIDED 0, EPS_TRAINED_KNOWN 0. 330 cells =
  22 parameters x 5 coefficients (init_std, lr, eps_init, eps_trained, wd) x 3 axes (head_dim, heads, depth). The case
  lists no beta coefficients, so the engine's 1-beta1 / 1-beta2 columns are not compared.
- All 14 DIFF cells are head_dim cells of `blocks.*.attn.mha.in_proj_weight` (5), `in_proj_bias` (4) and
  `out_proj.weight` (5); every heads and depth cell agrees.
- Coin (secrets.randbelow(2) = 1, rule: 1 means A is the engine): A = engine, B = blind. One linked group.
- Reading: engine axes head_dim, heads, L mapped to head_dim, heads, depth. Engine init "1" read as exponent 0 on every
  axis; engine init "0" read as "zero" (blind gives "zero"). Engine's single eps column used for both eps_init and
  eps_trained. blocks.0.* mapped to blocks.*. Multiplier column all 1; no knobs on either side.
- The eps_trained rule did not apply: on the two in_proj eps_trained cells the blind eps_init (-1) differs from the
  engine's eps (-3/4), so they are compared literally (DIFF).
- Omissions: none; the blind JSON has every trained parameter and no extra key; pos_embed absent on both sides.
- Blind open declarations: placement of the 1/L between gate and branch output layers (chose a=0, equal to the
  engine's cells: AGREE); zero gradient of the key part of in_proj_bias (stated neutrally to the referee); v learning
  sub-maximally along head_dim under the fused in_proj (no family); a possible h^-1/2 effect on upstream tensors'
  eps_trained / lr, not applied (the chosen values agree with the engine).
- Blind assumptions with no same-named counterpart in engine/stated.txt (names only): Adam update read as sign-like
  with eps below |sqrt(v)|; dk aligned with q0 and head-output gradient aligned with v after training (engine states
  "spread attention", "aligned head change"); eps set by the asymptotically dominant rows of in_proj; CompleteP-type
  1/L via out_proj / fc2; weight decay measured at the fed layer with wd ~ 1/lr for zero-init tensors; backward
  signal through the logit path treated as CLT-sized.
