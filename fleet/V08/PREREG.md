# F200-V08 preregistration (written before any training run)

Master bbf02df. The compiled verified core is not available here (no Lean toolchain in the time budget): `derive_for` /
`parameterize` run on the conservative path (`CoreUnavailableWarning`), the setup helpers (`init_`, `param_groups`)
refuse. So `run.py` reads the width exponents of init std, lr and eps from `parameterize(derive_for(graph, ADAM), ADAM)`
at run time and applies them by hand, anchored at width 64 (seen in a probe: fc1 std 1 / lr 1 / eps n^-1, fc2
n^-1/2 / n^-1 / n^-1, head n^-1 / n^-1 / 1).

## Setup

- Model: the README quickstart MLP, `head(tanh(fc2(tanh(fc1 x))))`, d = 8 inputs, 2 outputs, no biases, float64.
  Widths n = 64, 128, 256, 512, 1024. Gaussian init, std 1/sqrt(fan_in) at n = 64, moved by the engine's exponents.
- Loss: MSE (mean over batch and outputs), full batch, targets y ~ N(0, 1) fixed per seed. Seeds 0, 1, 2 (data and init).
- Data. Main: P = 32 Gaussian inputs (P > d: correlated features). Control ("orthogonal features"): P = 8 inputs
  sqrt(8) e_p (orthogonal; hidden features orthogonal up to O(n^-1/2)).
- Updates, lr = c x engine lr (c the base lr at n = 64): `sign` (W -= lr sign(G)) at T = 1 and T = 64; `adam`
  (betas 0.9 / 0.999, bias-corrected, eps = 1e-12 x engine eps) at T = 64 (Adam's step one is the sign step).
  Cells: {sign T1, sign T64, adam T64} x {main, control}.
- Per (cell, seed, width): L_T(c) on c = 2^k, k from -16 to 6 in steps of 1/4.
  - Break-even c*: the first upward crossing of L_T(c) = L_0 above the grid argmin (which must have L_T < L_0),
    refined by 8 bisections in log c.
  - Divergence edge c_div: the first c above c* with L_T >= 10 L_0 or non-finite, refined the same way (100 L_0 also
    reported, descriptive).
- Meeting fans, measured at step one from the action, never from a loss sweep: A^2(n) = mean over batch and outputs of
  (J U)^2, the forward-mode derivative of the network output along the engine-scaled sign step U (c = 1).
  Joint: every parameter stepped. Per read: one parameter stepped. Seed-mean A^2 regressed on 1/n over the five
  widths: A^2 = A_inf^2 (1 + h/n). h_J is the joint fit's h; h_l the per-read ones. Reference (the shipped per-read
  law, `finite_width.SignAction.meeting`): h = (pi/2) P_eff - 1, P_eff <= P; for the control's fan-n reads the
  reference value is P_eff = P = 8, h = 11.57 (checks the measurement against the shipped law; descriptive).

## Predictions and pass rules

**P1a (fans differ).** |h_J - h_l| >= 2 for each fan-n read l (fc2, head), main data. The ratio is reported, not judged.

**P1b (break-even law).** Per cell, rho(n) = log2 c*(n) + log2(1 + h_J/n), seed-mean (h_J always the step-one fan of
that data condition). PASS iff (i) max_n |rho(n) - mean rho| <= 0.10 octave, and (ii) its RMS residual is below that of
h = 0 (no law) and of each per-read h_l put in h_J's place. If c* moves less than 0.20 octave across the widths the
cell is "no power", not a pass. P1 holds iff P1a holds and P1b passes in the three main cells; control cells are
reported separately (same rule, the control's own h_J).

**P2 (divergence edge rises).** Per cell: seed-mean c_div strictly increases over consecutive widths and every seed's
OLS slope of log2 c_div on log2 n is > 0. P2 holds iff every main cell passes; control cells reported separately.

Not theory inputs: nothing here feeds the engine. Known limits, stated up front: h_J is a measured step-one action fan
(a fit over five widths, three seeds), not a closed form; the edge threshold (10 L_0) is a convention, since a sign
step cannot blow up in finite T.
