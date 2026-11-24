# unet_adafactor normaliser notes

Counts (1280 cells: 128 parameter keys, engine `.blocks.0.` read as `.blocks.*.`, x 5 coefficients x 2 axes; no
knobs): AGREE 1247, ONE_SIDED 24, EPS_TRAINED_KNOWN 9, DIFF 0, NA_BOTH 0.

- ONE_SIDED (24, all `k.bias`, lr / eps_init / eps_trained / wd x width / depth, three attention groups
  `down.1.blocks.*.attn`, `mid_attn`, `up.0.blocks.*.attn`): engine `-` (n/a, untrained); blind gives q.bias's
  numbers while declaring in `open` that the gradient is exactly zero and lr / eps / wd have no effect. Both sides
  state zero gradient; compared literally (blind gave numbers), so ONE_SIDED, not NA_BOTH. Referee: all 24
  EQUIVALENT (high).
- EPS_TRAINED_KNOWN (9): `{down.1.blocks.*.attn, mid_attn, up.0.blocks.*.attn}.{q.weight, q.bias, k.weight}:eps_trained:width`:
  engine n^-5/2 (= blind eps_init); blind eps_trained n^-3/2.
- A/B coin: 0 -> A = blind, B = engine.

Readings:
- Engine init std `0` read as "zero"; `1` on GroupNorm gains (constant init) read as "const"; `1` on
  `conv_in.weight` (random init, fixed fan-in 27) read as exponent 0. Engine `-` row (`k.bias`) read as "n/a" for
  lr / eps / wd; its init `0` as "zero".
- Engine single eps column used for both eps_init and eps_trained. Multiplier, 1-beta1, 1-beta2 columns all 1: no
  cells (betas fixed, no knobs).
- Blind `init_std` given as a bare string ("zero" / "const") applied to both axes.
- Blind open families: q/k split a + b = 1/2, chosen a = b = 1/4 (equals the engine's exchange midpoint n^-3/4 /
  n^-5/4: AGREE); k.bias zero gradient (above); GroupNorm gain decay reading (exponent 0, AGREE).
- No parameter omitted by either side; blind JSON parsed without repair.

Blind assumptions with no direct counterpart in `engine/stated.txt` (names only): Adafactor update Theta(1) per
entry / clip size-independent (engine: "update clipping changes no exponent", "factored second moment tracks g^2");
q aligns with k after training (engine: "aligned head change", "exchange midpoint"); CompleteP-style alpha = 1 with
1/L on zero-init writes (engine: "depth coherence policy", "trained depth coherence"); eps compared to G_ij^2
(engine: "factored second moment tracks g^2", "eps below the trained gradient"); lr*wd fixed. Engine-only items
include "spread attention", "norm eps dominance", "row-block spectra comparable", "non-lazy tensors: open",
"previous-solve fixed point".

Audit: `audit_cells.md` uses the compact per-parameter table format (W7_unet's) with ids `<param>:<coef>:<axis>`;
non-agreed cells marked `not claimed`. Three planted controls in `audit_controls.json`.
