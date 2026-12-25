# Blind check: normalisation and depth (master bbf02df)

Engine code untouched. Full tables: `TABLES.md` (closed form / MC +- SE / engine / ratios / verdict per parameter,
shape and optimizer, plus the engine's rule tables). Method and the independent derivation: `README.md`.

## Setup

18 cases (`run.py: CASES`): RMSNorm / LayerNorm / no norm, with and without gain and bias; pre-norm, post-norm
(`stream_map`), final-norm-only and plain (no residual) stacks; residual scale L^-1, L^-1/2 and free; one- and
two-matrix branches; tanh and relu. One-hot tokens (M = 16), V = 4 classes, batch 4, cross-entropy, engine base width 16
and base depth 1. Widths 64 / 256 / 512 at L = 4; depths 2 / 8 / 32 at n = 128. Three independent seed blocks per shape
(3000 / 1500 / 1500 / 400 seeds per block at n = 64 / 128 / 256 / 512; 1000 at L = 32); a row is OFF only when all three
blocks are off by more than max(2%, 3 SE) on the same side. The torch replica was checked against the shipped
`validate.measure_first_step` (300 seeds, all quantities within SE).

## Verdicts

| # | what | engine / MC | verdict |
|---|---|---|---|
| E | Width and depth exponents of init std and lr (SGD, Adam), every case and shape | equal to the independent derivation | ok |
| C0 | SGD gains of U, W, W_a, W_b, v, biases, final gain; Adam gain and step of U, v; all SGD step RMS | 0.93-0.97 at n = 64, 0.99-1.00 at n = 512 | ok (finite width only) |
| F1 | Gain of an in-block norm read by tanh (pre and plain, one matrix) | SGD gain x4.1-4.3, SGD step x2.07, Adam gain x1.97-2.01, at every width and depth | **bug** |
| F2 | Adam gain of dense parameters with two or more uses (W, W_a, W_b, norm gains and biases) | +4.5% to +8.5%, flat or growing with width; exact at batch 1 | **bug** (inside the engine's stated 15% band) |
| F3 | Adam step norm with relu inputs or relu-gated rows (W, W_a, W_b, in-block ln, ln_b) | +4.7% at every shape (= 1 / sqrt(1 - 2^-4)) | **bug** (the MLP "exact zeros" bug, still present here) |
| F4 | SGD `step_fro` of biases | +3% to +8.5% against E‖step‖, 1.00 against sqrt(E‖step‖²) | definitional (Jensen), not a bug |
| F5 | First step refused for tanh stacks | every tanh case at L = 32, five of eleven at L = 8 | **spurious refusal** |
| F6 | Post-norm gain under SGD, tanh (post/rms+g+b) | +3.2% at n = 512; my closed form is +3.5% too | unresolved, small |

Exponents: the engine/MC ratio of every flagged row is flat across n = 64..512 and L = 2..32, and every unflagged
row tends to 1, so no exponent is wrong in either axis. Rules found (mine = engine): std U 1, W n^-1/2, v n^-1;
SGD lr U n, vectors n, W L^(2a-1), v n^-1; Adam lr U 1, vectors L^(a-1), W n^-1 L^(a-1), v n^-1; post-norm gain and
bias lr L^-1 (Adam), n L^-1 (SGD); free residual scale solves to L^-1.

## Representative rows (n = 512, L = 4, batch 4; all shapes in `TABLES.md`)

Engine / MC by shape, `!` = off in all three blocks:

| case, opt, param, quantity | n64 L4 | n256 L4 | n512 L4 | n128 L2 | n128 L8 | n128 L32 |
|---|---|---|---|---|---|---|
| pre/rms+g+b tanh, sgd ln gain (F1) | 4.125! | 4.283! | 4.273! | 4.207! | 4.210! | refused |
| pre/rms+g+b tanh, sgd ln step (F1) | 2.061! | 2.081! | 2.077! | 2.071! | 2.071! | refused |
| pre/rms+g+b tanh, adam ln gain (F1) | 1.974! | 2.002! | 2.001! | 1.985! | 1.990! | refused |
| plain/rms+g+b tanh, sgd ln gain (F1) | 4.171! | 4.290! | 4.320! | | | |
| pre/rms tanh a=1, adam W gain (F2) | 1.045! | 1.062! | 1.066! | 1.054! | 1.055! | refused |
| pre/rms+g+b tanh, adam ln_b gain (F2) | 1.056! | 1.060! | 1.058! | 1.058! | 1.056! | refused |
| pre/rms+g+b tanh, adam ln_f_b gain (F2) | 1.075! | 1.080! | 1.080! | 1.077! | 1.073! | refused |
| post/rms+g+b tanh, adam ln gain (F2) | 1.077! | 1.077! | 1.075! | 1.080! | 1.070! | refused |
| pre/layer+g+b relu one, adam W gain (F2+F3) | 1.081! | 1.091! | 1.092! | 1.084! | 1.088! | 1.089! |
| pre/layer+g+b relu one, adam W step (F3) | 1.047! | 1.047! | 1.048! | 1.047! | 1.047! | 1.047! |
| post/layer+g+b relu two, adam W_b gain (F2+F3) | 1.097! | 1.092! | 1.096! | 1.089! | 1.101! | 1.103! |
| pre/layer+g+b relu one, sgd ln_f_b step (F4) | 1.078! | 1.080! | 1.079! | 1.077! | 1.075! | 1.077! |
| post/rms+g+b tanh, sgd ln gain (F6) | 1.031! | 1.033! | 1.032! | 1.039! | 1.018 | refused |
| pre/rms tanh a=1, sgd W gain (C0) | 0.954! | 0.986 | 0.996 | 0.972! | 0.972! | refused |
| pre/rms+g+b tanh, adam U gain (C0) | 0.999 | 1.006 | 1.00 | 1.004 | 1.003 | refused |
| pre/rms+g+b tanh, adam v gain (C0) | 1.007 | 1.009 | 1.01 | 1.007 | 1.008 | refused |

My closed form / MC is 0.99-1.00 on every one of these rows at n >= 256 except F6 (1.035).

## Root causes

**F1. Norm gain feeding a non-homogeneous activation.** `tensor_engine/primitives/norm.py:540-546` (`gradient`)
builds the gain's `GradientLaw` from the backward signal `g` and the normalised input `xhat` as independent factors;
the backward signal comes from `step_constants.pointwise_rule` (732-778: "the gradient times f'(x), independent of
it"). When the norm's output a = gain * xhat is the activation's own argument, the gradient entry is
e * phi'(a) * a with e independent of a, and phi'(a) and a are the same variable.
Correct law: SGD E G² ∝ E[(phi'(a) a)²], Adam E|G| ∝ E|phi'(a) a| (per use, then the multi-use mixture), over the
law of a. tanh at unit RMS: E[(phi' a)²] = 0.1078 against E phi'² E a² = 0.4644 (x4.31); E|phi' a| = 0.3042 against
0.4849 (x1.594, the batch-1 Adam ratio measured as 1.605). relu is homogeneous (phi'² a² = relu(a)² up to the same
factor) and is exact; with a two-matrix branch the gain feeds a linear map and is exact. General rule: a pointwise map's
adjoint must carry its joint law with its argument to any parameter whose input statistic is that argument
(E[phi'(a)^k a^k], a one-dimensional quadrature the engine already has for the forward moments).

**F2. Adam gain reads the uses' backward signals as independent.** `tensor_engine/step_constants.py:1213`
(`expected_l1`): `root = gamma_root_var(law.effective_uses, ...)`, E sqrt(Σ_u w_u) over independent unit-mean
energies. Given the batch, G_ij = Σ_u e_ui x_uj with Cov(e_u, e_u') = σ² b(u,u') <l_u, l_u'>, l_u the logit
cotangents p - y: the uses share the readout, so the conditional variance is the quadratic form
Σ_uu' <l_u, l_u'> b(u,u') x_uj x_u'j, not a sum of independent energies. Its mean is right (so SGD is exact), its
root's mean is lower. Independent / correct, by direct quadrature (B = 4, V = 4): bias 1.089, Gaussian input 1.052,
tanh 1.063, relu 1.021; for a bias the ratio tends to sqrt(V-1) / chi_mean(V-1) = 1.085 as B → ∞, so it does not
vanish with batch. Replacing my law's cotangent Gram by its diagonal reproduces the engine to 1% (`diagnose.py` [4]),
and at batch 1 engine / law is 1.000-1.003. Correct law: E|G_ij| = sqrt(2/π) E sqrt(Σ_uu' Λ_uu' b_uu' x_uj x_u'j) with
Λ the Gram of the loss cotangents under the declared data law (rank <= V-1).

**F3. Adam step norm counts exact zeros.** `tensor_engine/calculus.py:1745`
(`StepResponse(law.grad_l1(), math.sqrt(law.nonzero()))`) with `GradientLaw.nonzero`
(`step_constants.py:1094-1099`), which counts every entry of an active column. A relu input is exactly zero with
probability 1/2 per use, so a column (or, for a parameter behind a relu-gated cotangent, a row) of G is identically
zero with probability 2^-K over K independent uses, and sign(0) = 0: step norm sqrt(numel (1 - 2^-K)), 0.968 at K = 4
(measured 1/1.047 at every width and depth). The gain inherits two further relu terms beyond F2: the Gamma match of
`gamma_root_var` to a binomial mixture of chi means (1.7237 against the exact 1.6771, x1.028), and about 2% I have
not attributed. Correct law: nonzero = numel * (1 - P(all uses at the atom)), from `Stat.atom` / `row_atom`, which
the engine already carries.

**F4.** SGD `step_fro` = sqrt(gain) = sqrt(E‖G‖²) (`calculus.py:1238-1242`); the mean norm is lower by Jensen where
the norm fluctuates (a bias's gradient has V-1 = 3 degrees of freedom: 0.92). Matches MC's root mean square to 0.5%.
A documentation point only.

**F5. Refusal at depth.** `tensor_engine/constants.py:248` (`correlation_midpoint`): the width tolerance is relative
to min(|low|, |high|, 1 - high). A same-token pair's correlation is exactly 1; after enough tanh layers it arrives as
0.9999999999999999, the enclosure is [1 - 1.8e-8, 1], and 1 - high = 0 makes any nonzero width a refusal ("the
correlation map at input RMS 1, rho 1 is enclosed only in [0.999999982, 1]"). Seen at batch 1 too. relu stacks never
refuse. Correct behaviour: identical inputs have correlation exactly 1 structurally (the engine has this fact: the
uses are the same token), not from floating-point propagation; or the tolerance needs an absolute floor.

**F6.** Post-norm gain, SGD, tanh, one matrix: engine +3.2% and my own leading-order law +3.5% at n = 512, not
shrinking with width (1.054 → 1.039 → 1.035 for mine). Both laws drop the same term; I have not found it. With a
relu two-matrix branch the same parameter is within 1%.

## Limits of this check

- My closed form is wrong for the Adam gain of U in the two plain (no residual) stacks (+12% tanh, +39% relu); the
  engine is within 3% of MC there, so no engine claim rests on it.
- Function-space `rms` is documented by the engine as a lower bound; measured 0.87-0.99 except under F1 (x3.8-4.0
  SGD, x1.86 Adam for the gain). `aligned` follows the gains exactly (same ratios).
- Function-space readings were not taken at n = 512 or L = 32.
- One data law (uniform one-hot tokens, V = 4, batch 4, plus the batch-1 control below); sequence length 1.
- Tracing a torch post-norm module through `frontend.trace` gave block-matrix init std L^-1/2 n^-1/2 where the Graph
  API with a free residual scale gives L^-1; not adjudicated.
- The Lean build and the pytest suite were not run (no engine change); the verified core was built and used.

## Batch-1 control

Two cases rerun in MC at batch 1 (one use per parameter entry; tables appended to `TABLES.md`). Engine / MC:

| case, opt, param, quantity | n64 L4 | n256 L4 | n512 L4 | n128 L2 | n128 L8 | n128 L32 |
|---|---|---|---|---|---|---|
| pre/rms+g+b tanh, adam W gain (F2 gone) | 0.994 | 0.998 | 1.003 | 0.998 | 0.998 | refused |
| pre/rms+g+b tanh, adam ln_b gain (F2 gone) | 1.007 | 1.001 | 1.006 | 1.004 | 1.004 | refused |
| pre/rms+g+b tanh, adam ln gain (F1 stays, 1.594 predicted) | 1.606! | 1.603! | 1.609! | 1.604! | 1.605! | refused |
| pre/rms+g+b tanh, sgd ln gain (F1 stays, 4.31 predicted) | 4.170! | 4.266! | 4.322! | 4.237! | 4.238! | refused |
| pre/layer+g+b relu two, adam W_a gain (F2 gone) | 0.996 | 1.000 | 0.999 | 1.000 | 1.001 | 1.000 |
| pre/layer+g+b relu two, adam W_a step (F3: sqrt 2 at K = 1) | 1.417! | 1.415! | 1.415! | 1.417! | 1.416! | 1.414! |

F2 vanishes with one use, F1 does not depend on the batch, and F3 grows to 1 / sqrt(1 - 2^-1) = 1.414 exactly as
the zero-count law says. `DIAGNOSE.txt` holds the quadrature attributions (`diagnose.py`).
