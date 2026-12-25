# F200-V12 preregistration: AdamW equilibrium under the engine's decay coefficients

Written before any run. Master bbf02df. Script: `fleet/V12/adamw_equilibrium.py`.

## Setup
`model_zoo.deep_transformer()` (engine-derived branch scale), base vocab 32, d_model 16, heads 2, head_dim 8, d_ff 32,
ctx 16, base depth 2. Width ratios 1, 2, 4; depth ratios 1, 2; seeds 0, 1, 2. Shipped path: `derive_for`,
`parameterize`, `GraphModel`, `param_groups`, `EngineOptimizer`, `ADAM`, default betas / eps. Online batches (16
sequences) of a fixed sparse Markov chain. Base lr 1e-2, base wd 1 (lr wd = 1e-2) unless stated. Constant lr.
Matrices = stepped parameters with >= 2 dims; statistics per engine parameter name (median over layer copies, mean
over seeds); plateau = mean over the last 20% of checkpoints.

Engine prediction per group, read from the rendered groups (never hand-written): equilibrium angle per step
theta = sqrt(2 lr_g wd_g); horizon 1 / (lr_g wd_g). The O(1) prefactor (momentum) is not claimed; slopes are.

## Predictions and verdict rules
P1 (default `decay_radius`): theta_eq is width- and depth-invariant. Statistic: least-squares slope of log theta_eq
in log width (per depth) and log depth (per width). CONFIRMED if every name's |slope| <= 0.10 on both axes;
REFUTED if any name's |slope| > 0.20; else MIXED. Run length 10 horizons.
Plant: every group's wd times width_ratio^(1/2): predicted width slope 0.25. The statistic has power if the plant's
slopes lie in [0.15, 0.35] for every name; otherwise P1's verdict is void (NO POWER).

P2: time to equilibrium ~ 1/(lr wd). Base and largest shape, (lr, wd) in {(1e-2, 4), (1e-2, 1), (1e-2, 0.25),
(2e-2, 0.5)}, each run 10 horizons. t_eq = first checkpoint from which the 5-checkpoint running mean of theta stays
within 10% of the plateau; names whose initial theta is within 25% of the plateau have no resolvable warmup and are
excluded (counted). Statistic: slope of log t_eq in log(lr wd). CONFIRMED if the median slope over names is in
[-1.2, -0.8] and (2e-2, 0.5) agrees with (1e-2, 1) within 25%; REFUTED if outside [-1.4, -0.6]; else MIXED.
Secondary (descriptive): e-folding time of <W_t, W_0> / <W_0, W_0>.

P3 (`decay_radius='init'`, base wd 4; run 8 horizons of the slowest matrix group, capped at 6000 steps; groups run
under 5 of their own horizons are excluded): (a) Frobenius ratio F = ||W_T|| / ||W_0|| is held: width slope of log F
within +-0.15 for nonzero-init names; (b) aligned output share A = (||W x|| / (||W|| ||x||)) / (the same with W
replaced by Gaussian noise), on the weight's actual input over a fresh batch, grows ~ n^(1/2): width slope of log A
for names whose fan-in grows with width. CONFIRMED if the median slope is in [0.35, 0.65]; WEAKER if in (0.10, 0.35);
REFUTED if <= 0.10. The default arm's A is reported beside it (descriptive).

Control: `Sphere(ADAM)`: every matrix on a sphere has F = 1 to 1e-4 at every checkpoint and theta flat in time
(first-20% mean within 25% of plateau... descriptive) at every size; a failure voids the measurement code.

No tolerance is changed after seeing data; deviations are listed in the report.
