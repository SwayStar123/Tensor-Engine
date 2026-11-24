# gnn_shampoo normaliser notes

Counts (220 cells, 22 parameters x 5 coefficients x 2 axes, no knobs): AGREE 218, EPS_TRAINED_KNOWN 2, DIFF 0,
ONE_SIDED 0, NA_BOTH 0. No referee (nothing disputed); `referee_cells.md` says so, `referee_unblinded.json` is empty.

- EPS_TRAINED_KNOWN: `edge_encoder.weight:eps_trained:depth` (engine eps L^-1; blind eps_init -1, eps_trained 0),
  `edge_encoder.bias:eps_trained:depth` (engine L^(-1/2); blind eps_init -1/2, eps_trained 0).
- Reading: engine `layers.0.*` mapped to `layers.*.*`; engine init std `0` read as "zero"; engine init std `1` on the
  LayerNorm gains (`layers.*.norm.weight`, `norm.weight`, constant-initialised in the source) read as "const", as in
  W7_gnn. Multiplier, 1-beta1, 1-beta2 columns are all 1 and not cells (betas fixed, no knobs).
- Blind open families, chosen member equal to the engine's value (AGREE): `readout.2.weight` wd width ([1/2, 1],
  chose 1/2); `update.2.weight` init depth (-1/2 .. -1, chose -1). Also open: edge-encoder eps depth (init vs trained
  coherence; gives the two EPS_TRAINED_KNOWN cells); wd for 1-d parameters (= -(lr exponent) if decayed).
- No parameter omitted by either side; blind JSON parsed without repair.
- Blind assumptions not among engine `stated.txt` names: spectral muP condition (lr ∝ sqrt(fan_out/fan_in)), depth-muP
  1/L multiplier folded into update.2, coherent summation over layers onto the shared edge encoding in the trained
  regime, lr*wd fixed, dL/dy = O(1). Engine-stated items with no blind counterpart include: eps below the trained
  gradient, full_rank_gradient, independent data coordinates, norm eps dominance, trained depth coherence, readout
  coherence generic constants, non-lazy tensors.
- A/B coin: 0 -> A = blind (no referee used).
