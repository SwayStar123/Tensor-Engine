# dit_ademamix normaliser notes

- Counts: AGREE 588, NA_BOTH 28 (pos_embed, untrained), DIFF 0, ONE_SIDED 0, EPS_TRAINED_KNOWN 0. 616 cells =
  22 parameters x 7 coefficients (init_std, lr, eps_init, eps_trained, wd, one_minus_beta1, one_minus_beta2) x 4 axes.
- Coin (secrets.randbelow(2) = 0, rule: 1 means A is the engine): A = blind, B = engine. No referee (no disputed cell).
- Reading: engine axes n, L, B, D mapped to width, depth, batch, duration (author_notes.md). Engine init "1" read as
  exponent 0 on every axis; engine init "0" read as "zero" on every axis (blind gives "zero"). Engine's single eps
  column used for both eps_init and eps_trained. blocks.0.* mapped to blocks.*.*. No knobs on either side.
- Omissions: none; the blind JSON has every trained parameter and no extra key; pos_embed absent on both sides.
- The blind side declared four open families (fused in_proj width split a=b=1/4; in_proj eps_init q/k vs v rows,
  chose -3/4; placement of the 1/L between gate and branch weights, chose g=0; out_proj/fc2 init depth exponent,
  chose -1). Each chosen member equals the engine's value, so the cells are AGREE.
- Blind assumptions with no same-named counterpart in engine/stated.txt (names only): eps_init read at each tensor's
  first nonzero gradient; queries aligned with keys after training (engine states "spread attention"); CompleteP-type
  1/L branch scale; weight decay wd ~ 1/lr (width/depth) and decay per run-fraction fixed (batch/duration); Adam SDE
  noise-dominated reading; base init stds as tuned at the base.
