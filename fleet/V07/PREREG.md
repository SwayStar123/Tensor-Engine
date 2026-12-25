# F200-V07 preregistration (written before any run; master bbf02df)

Claim under test: per-group first-step function-space updates join by their kernel overlap on the loss's uses, not in
quadrature (draw independence). `StepConstants.function_space` (`tensor_engine/step_constants.py`) joins a readout
(`mixed=False`) with other groups in quadrature (its aligned part sits in its `own` term).

Quantities (all per unit base lr, shipped path: `step_constants`, `validate.measure_first_step`, float64, eta 1e-6):
`rms_g` = RMS over uses x logits of the logit change when group g alone steps; `J = rms_AB / sqrt(rms_A^2 + rms_B^2)`
(quadrature: 1; fully aligned equal groups: sqrt 2); `S = rms_AB / (rms_A + rms_B)` (sum of aligned parts: 1).
Seeds are pooled as sqrt(mean rms^2); se by bootstrap over seeds.

E1 (SGD, batch 1, seq 1). `mlp(depth=1, act="relu", biases=False)`, in 8, out 8, hidden 64/256/1024, 48 seeds.
A = {W_in}, B = {W_out}. Prediction of the claim: measured J > 1 by more than 3 se and rising toward the aligned-sum
value with width; the engine's predicted joint rms / measured joint rms < 1 beyond the SGD band (0.30) at some width,
while the single-group ratios are closer to 1 than the joint. Falsified if measured J is within 3 se of 1.

E2 (sign step = Adam at step 1, same model with depth 2: groups W_in, W_h1, W_out).
 a. Function space, batch 1: C_gh = E<df_g, df_h> / sqrt(E|df_g|^2 E|df_h|^2), 3x3, for the sign step; rho_gh the same
    for SGD. Check C_gh = (2/pi) arcsin(rho_gh). Pass: every off-diagonal within max(3 se, 0.03).
 b. Step space (where the arcsine law is the Gaussian closed form): three linear branches y = sum_g W_g x_g read by one
    loss, inputs Gaussian with a fixed 3x3 correlation P, batch 64 (Gaussian summed gradients) and batch 1 (rank one).
    C_gh = mean over entries of sign(G_g) sign(G_h) vs (2/pi) arcsin(P_gh). Pass at batch 64 within max(3 se, 0.02);
    at batch 1 the rank-one product form (2/pi arcsin P_gh) x 1 (shared delta) is expected, so the same value.
 Either outcome of (a) is reported as measured; (a) failing with (b) passing means the arcsine form holds for the steps'
 covariance but not for their function-space overlap.

Control (plain torch, the engine refuses a function-space reading over two loss inputs): shared trunk, two readouts on
disjoint cross-entropy losses, groups = the two readouts, SGD batch 1, joint RMS over both losses' logits. Prediction:
J = 1 to 1e-6 (disjoint supports), i.e. quadrature is right.

Output: REPORT.md with the numbers, and a failing-test snippet for `step_constants` (joint rms of {W_in, W_out} against
the measurement within the SGD band). No engine, test or doc edits.
