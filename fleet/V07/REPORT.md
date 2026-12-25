# F200-V07 report (master bbf02df, verified core built; 48 seeds, float64, eta 1e-6)

Scripts: `joint_step.py` (E1, E2a; shipped path), `sign_branches.py` (E2b), `control_disjoint.py`,
`test_joint_join_snippet.py` (fails on master). Raw: `e1.json`, `e2a.json`, `e2b.txt`, `control.txt`.

## E1: SGD, batch 1, `mlp(depth=1, relu, no biases)`, A = W_in, B = W_out

`StepConstants.function_space` joins the two in exact quadrature (J_pred = 1.000 at every width): the readout is not
`mixed`, so its aligned change sits in its `own` term and never meets W_in's in the `coherent` double sum.

Balanced (each group's lr divided by the engine's single-group rms, so both predicted rms are 1):

| width | meas rms A | meas rms B | meas joint | engine joint | J meas (se) | S meas | engine / meas joint (se) |
|---|---|---|---|---|---|---|---|
| 64 | 1.112 | 0.934 | 1.983 | 1.414 | 1.365 (0.004) | 0.969 | 0.713 (0.025) |
| 256 | 1.003 | 0.996 | 1.980 | 1.414 | 1.401 (0.001) | 0.990 | 0.714 (0.012) |
| 1024 | 0.992 | 0.970 | 1.957 | 1.414 | 1.411 (<0.001) | 0.998 | 0.723 (0.006) |

The joint is the sum of the aligned parts (S -> 1, cos(df_A, df_B) 0.915 / 0.975 / 0.993), J -> sqrt 2 times quadrature
(1.401 at width 256, 1.411 at 1024; the task's 1.407 lies between). The single groups are right (engine / measured
0.90-1.07 at 64, 1.00-1.03 at 256 and 1024), so the miss is the join alone.

Preregistered predictions: measured J > 1 by > 3 se: **holds**. "Engine joint / measured outside the 0.30 SGD band":
**does not hold**: the miss is 1/sqrt 2 = 0.71, just inside the band (0.713, 0.714, 0.723), so a band test on the joint
rms does not see it; the snippet tests the join ratio instead (engine 1.000, measured 1.401, se 0.001).

Deviation from the prereg: the balanced reading was added after the first run. At equal base lr W_out's change is 50x
W_in's (rms 10.6 vs 0.20 at width 64), so J is 1.016 either way and the unbalanced table cannot discriminate (in
`e1.json`). The engine's balanced numbers come from `ParamStep.lr` rescaled through `dataclasses.replace`, not a public
API.

Not reproduced: the shipped ".334 vs .472" miss. Neither number is in `tensor_engine/step_constants.py`;
`tests/known_misses.py` has -0.472 only for an unrelated h_x_beta width slope. I did not find which miss the task means.

## E2: sign step (Adam's first step)

a. Function space, `mlp(depth=2)`, groups (W_in, W_h1, W_out), batch 1. C_gh vs (2/pi) arcsin(rho_gh), rho the SGD overlap:

| width | pair | rho SGD | C sign (se) | arcsine | diff |
|---|---|---|---|---|---|
| 64 | in-h1 / in-out / h1-out | 0.876 / 0.721 / 0.864 | 0.811 (0.016) / 0.514 (0.024) / 0.569 (0.026) | 0.680 / 0.512 / 0.664 | +0.131 / +0.002 / -0.095 |
| 256 | | 0.957 / 0.919 / 0.961 | 0.932 (0.005) / 0.596 (0.016) / 0.627 (0.013) | 0.813 / 0.743 / 0.822 | +0.119 / -0.146 / -0.196 |
| 1024 | | 0.989 / 0.981 / 0.990 | 0.982 (0.002) / 0.637 (0.009) / 0.643 (0.008) | 0.907 / 0.876 / 0.911 | +0.075 / -0.239 / -0.268 |

**Fails** (preregistered pass: within max(3 se, 0.03)). The arcsine form is not the function-space overlap of sign
steps: the two hidden matrices' changes go to full alignment (0.98), above the arcsine, and a hidden group against the
readout saturates near 0.64, below it. My reading, not tested: the hidden changes lie along the loss gradient l and the
readout's along sign(l), whose cosine is |l|_1 / (sqrt V |l|_2).

b. Step space, three linear branches with input correlation P (0.3, 0.6, 0.8), mean of sign(G_g) sign(G_h):

| batch | C sign (12, 13, 23) | se | (2/pi) arcsin P | diff |
|---|---|---|---|---|
| 1 | 0.191, 0.413, 0.571 | 0.017, 0.017, 0.014 | 0.194, 0.410, 0.590 | -0.003, +0.004, -0.019 |
| 64 | 0.214, 0.415, 0.603 | 0.005, 0.006, 0.004 | 0.194, 0.410, 0.590 | +0.020, +0.005, +0.013 |

**Passes** the preregistered band (max(3 se, 0.02)), narrowly at batch 64 for pair 12 (+0.0199, 4 se): the measured
gradient correlation there is 0.316, not P = 0.3, whose arcsine is 0.205. So the arcsine closed form holds for the
covariance of the steps themselves, not for their logit changes.

## Control: disjoint losses (plain torch; the engine refuses a function-space reading over two loss inputs)

Shared trunk, two readouts on separate cross-entropies, SGD, batch 1: J = 1.000000 at widths 64, 256, 1024 (quadrature
exact, disjoint supports). Same script, trunk and readout 1 on loss 1: S = 0.977 / 0.998 / 1.000 (sum of aligned parts).
