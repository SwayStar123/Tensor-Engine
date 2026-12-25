# F200-V06 preregistration (written before any measurement)

Base: master bbf02df. Scripts: `synthetic.py`, `mlp.py` (this directory). Executed step: `torch.optim.Adam`
(float64, eps 1e-30, beta2 0.999, bias correction on); the update is `u_t = -(theta_t - theta_{t-1}) / lr`.

## Law under test

Per entry, gradient `g_t = mu + sigma xi_t`, `rho = |mu|/sigma`. Over independent noise streams (replicas),
coherent energy `C_t = sum_i (E u_{t,i})^2`, junk energy `J_t = sum_i Var u_{t,i}`, ratio `q_t = J_t / C_t`.
Step one is a sign step, `q_1 ~ (pi/2)/rho^2` for Gaussian noise. Prediction for the settled step
(`beta1^t << 1`, `v_hat ~ sigma^2`):

    q_T = (2/pi) q_1 (1 - beta1) / (1 + beta1),   beta1 in {0, 0.5, 0.9, 0.95}.

Reading of "after step one": the settled step, primary T = 400. Steps 2..T are reported unGated against the
finite-t form `(2/pi) q_1 (1-beta1)/(1+beta1) * (1+beta1^t)/(1-beta1^t)` (exploratory).

## Estimators

R replicas share mu, draw independent noise. Per entry `mean_i`, unbiased `var_i` across replicas;
`C = sum_i (mean_i^2 - var_i/R)` (bias-corrected), `J = sum_i var_i`. Statistic `S = q_T / q_1 * (1+beta1)/(1-beta1)`,
predicted `2/pi = 0.6366`. q_1 and q_T are both measured (same run), never computed from rho.

## Arms (3 seeds each: 0, 1, 2; all four beta1)

1. Synthetic noise-dominated: 2000 entries, Gaussian noise, rho_i uniform in [0.02, 0.1], random signs,
   sigma_i log-uniform in [1e-3, 1], R = 4096.
2. Synthetic signal-dominated control: same, rho_i uniform in [2, 4].
3. MLP (8 -> 16 tanh -> 1, squared loss, 4096 fixed samples, targets = 0.1 * teacher + unit noise), lr 1e-8 so the
   gradient law is stationary; R = 4096 replicas, each its own minibatch stream (with replacement), stacked in one
   `torch.optim.Adam`. Exact per-entry rho_i from the per-sample gradients of the full dataset at batch size B.
   - noise arm: B = 32, entries with rho_i <= 0.2;
   - signal control: B = 4096 with rho rescaled by the dataset (entries with rho_i >= 2);
   - exploratory: B = 2 (non-Gaussian noise), not gated.

## Decision rule (fixed now)

- Law CONFIRMED on an arm: `S / (2/pi)` within [0.95, 1.05] (synthetic) or [0.90, 1.10] (MLP) for every beta1 and seed.
- beta1 = 0 is the control isolating the 2/pi constant (momentum factor is 1): it must pass the same band.
- Signal-dominated control: `S / (2/pi)` must be > 2 or < 1/2 for every beta1 and seed (the law must fail there).
- DONE if all gated arms meet their rule; NEGATIVE if a noise arm fails or a signal control stays on the law;
  if an MLP entry set has fewer than 20 entries the arm is reported as not measured, not as a pass.
- No band, arm or entry threshold is changed after seeing data; any deviation from this file is listed in REPORT.md.

## Amendment A1 (after a 6-step smoke run, before any gated measurement)

The smoke run (seed 0, 6 steps, timings and entry counts only) showed: (a) with teacher scale 0.1 the MLP at B = 32
has 6 of 161 entries with rho <= 0.2, below the 20-entry floor; (b) the B = 4096 signal arm costs ~6 s per step.
Changes, bands and thresholds untouched:
- MLP noise arm and the exploratory B = 2 arm: teacher scale 0.01 (targets closer to pure noise), B unchanged.
  The original teacher-0.1 B = 32 arm is still run and reported as "not measured" if below the floor.
- MLP signal control: teacher scale 0.1, B = 512 (rho >= 2 set), and the four beta1 optimizers are stepped on one
  shared minibatch gradient computed at the beta1 = 0 parameters (parameters move ~1e-6 relative in 400 steps).
