# gnn normaliser notes

Counts (220 cells, 22 parameters x 5 coefficients x 2 axes, no knobs): AGREE 218, EPS_TRAINED_KNOWN 2, DIFF 0,
ONE_SIDED 0, NA_BOTH 0. No referee (nothing disputed); `referee_cells.md` says so, `referee_unblinded.json` is empty.

- EPS_TRAINED_KNOWN: `edge_encoder.weight:eps_trained:depth`, `edge_encoder.bias:eps_trained:depth` (engine eps
  L^(-1/2); blind eps_init -1/2, eps_trained 0).
- Reading: engine `layers.0.*` mapped to `layers.*.*`; engine init std `0` read as "zero"; engine init std `1` on the
  LayerNorm gains (`layers.*.norm.weight`, `norm.weight`, constant-initialised in the source) read as "const", as in
  W7_resnet_bn. Multiplier, 1-beta1, 1-beta2 columns are all 1 and not cells (betas fixed, no knobs).
- Blind open families, chosen member equal to the engine's value (AGREE): `readout.2.weight` init width (s <= -1/2,
  chose -1); `update.2.weight` init depth (<= -1/2, chose -1). Also open: wd reading for zero/const-init vectors;
  edge-encoder eps between -1/2 and 0 in depth.
- No parameter omitted by either side; blind JSON parsed without repair.
- Blind assumptions not among engine `stated.txt` names: Adam sign-like regime (eps small), loss derivative Theta(1),
  LN Jacobian Theta(1) / LN_EPS negligible, weight-decay balance at trained scale. Engine-stated items with no blind
  counterpart include: independent data coordinates (adj is a 0/1 mask), trained depth coherence, norm eps dominance,
  readout coherence generic constants, non-lazy tensors: open.
- A/B coin (no referee used): 1 -> A = engine.
