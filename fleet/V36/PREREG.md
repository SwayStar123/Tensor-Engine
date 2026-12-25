# F200-V36 preregistration: seed variance reduction for width-transfer lr sweeps (todo O3)

Written before any sweep result was seen (only a 10-run grid-placement smoke at seed 0).

**Setup.** `run.py`: 2-layer pre-norm transformer (QK-norm, RMS gains, GELU MLP), bigram Dirichlet(0.1) source over
64 tokens (entropy 2.370 nats), seq 16, batch 16, 100 Adam steps (betas 0.9/0.99, 5% warmup), widths 64/128/256/512,
7-point log2 lr grid per arm. Arms: `engine` (init std and Adam lr width exponents parsed from the shipped derivation
golden `deep / adam / default`; the live trace needs the compiled verified core, unavailable on this VM) and `sp`
(1/sqrt(fan_in) init, one global lr). Seeds 0..S-1, S as many as fit the budget (target 16).
**Common random numbers:** seed s fixes the init generator and the data stream in every (arm, width, lr) cell; the eval
set is fixed for all runs. Covariates per run: `loss0` (step-0 train loss) and `dlogit1` (RMS change of probe logits
after the first Adam step: the measured step-1 update size the engine's maximal-update rule sizes).

**Estimands.** (1) log2 lr* per (arm, width): vertex of a quadratic fit of mean log val loss on the 5 grid points
centred on the full-sample argmin (window fixed from all seeds so the estimator is smooth). (2) Transfer drift
lr*(512) - lr*(64) per arm. (3) Arm loss difference engine - sp at each arm's full-sample best grid lr, per width.

**Designs.** (I) independent seeds per cell (emulated: per-cell independent resampling of seeds; cells' marginals are
unchanged); (P) paired/CRN (seed indices resampled jointly); (CV) control variate Y - beta'(C - E C) per cell with C =
(dlogit1, loss0) and also dlogit1 alone; beta fitted on held-out seeds (first half) and applied to the other half; E C
from the run set (a cheap step-1-only run gives it at ~1% of a full run's cost). (P+CV) both.

**Closed form.** Delta method: Var(est) = g' Sigma g / n with Sigma the per-seed covariance of the cell values and g
the estimator's gradient. I uses diag blocks only (cross-cell covariance zeroed), P the full Sigma, CV the residual
covariance Sigma_YY - Sigma_YC Sigma_CC^-1 Sigma_CY. Measured: bootstrap variance of the estimator at the same n,
compared with the closed form.

**Output.** Seeds per arm for a 95% two-sided CI (z = 1.96, level fixed) of half-width h: h = 0.25 octave for lr* and
drift, h = 0.01 nats for arm loss differences; n = ceil((1.96 sigma_seed / h)^2) per design. Variance reduction factor
= sigma_I^2 / sigma_design^2. Verdict DONE if the factors are measured with bootstrap CIs; a technique with factor CI
including 1 is reported as no gain, not tuned.
