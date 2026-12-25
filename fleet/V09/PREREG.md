# F200-V09 pre-registration: H-SEP (separable terminal risk => gamma_D = -rho/(1+rho))

Written before any main-seed run. Base: master bbf02df. The H-SEP note itself is not in the repo; the claim is
taken from the task statement.

## Claim
On a class where terminal risk separates, R(tau, D) = f(T) + tau S(T) with T = tau D, f ~ T^-pi, S ~ T^sigma, the
loss-optimal lr at fixed D scales as D^gamma_D with gamma_D = -rho/(1+rho), rho = pi + sigma, and at the optimum
bias:thermal = f / (tau S) = (1+sigma)/pi. (Stationarity at fixed D: pi f = (1+sigma) tau S; holds with local
log-slopes pi, sigma.) tau = lr (batch fixed), D = steps, constant lr, for SGD and Adam.

## Predicted outcome
(a) linear regression, power-law spectrum: H-SEP holds. (b) tiny transformer: H-SEP fails (spectrum moves).

## Tasks
(a) online least squares, d = 512, H = diag(i^-1.5), bias spectrum lambda_i w*_i^2 ∝ i^-2 with R(0) = 1,
Gaussian x, label noise variance s2 (range-calibrated), batch 8, w0 = 0. Risk = exact population excess risk of
the last iterate, averaged over 32 data-stream replicas per seed.
(b) 2-layer pre-LN transformer (d 32, 2 heads, MLP 64, learned positions), next-token CE on a fixed random
order-2 Markov source (V = 16, L = 16), online batches of 16, torch default init. Risk = exact mean KL(source ||
model) of the last iterate on a fixed 2048-sequence eval set, averaged over 4 data-stream replicas per seed.
Optimizers: SGD (no momentum) and Adam (0.9, 0.999, eps 1e-8), on both tasks.

## Design
Grid lr_j = lr_0 2^(j/2), D_k = round(D_0 2^(k/2)); so T = lr D is constant on anti-diagonals j + k = m. One run per
(seed, replica, lr) to D_max, risk recorded at every D_k (constant lr: the checkpoint is the terminal risk at that
D). Three seeds (0, 1, 2). CRN: a seed fixes init and data stream for every lr. Grid ranges (lr_0, number of lrs,
D range, s2) are calibrated on seed 99 only so the fixed-D optimum is interior; seed 99 enters no result.

## Analysis (fixed before the main runs)
- eta*(D): vertex of a quadratic in log lr fitted to the seed-mean risk on the 5 grid points centred on the
  argmin; D counts only if the argmin is interior by >= 2 grid points. gamma_meas = OLS slope of log eta* on
  log D; SE = seed SE of the per-seed slopes.
- Fixed-T slice m: window = grid lrs within [eta_c/4, 4 eta_c], eta_c the eta* whose T* is nearest; quadratic fit
  R = a + b tau + c tau^2 and linear fit R = a + b tau. NL = |c| eta_c / |b| (fractional slope change at the optimum).
- Two horizons: m_lo, m_hi = the slices bracketing the range of T* over counted D, widened symmetrically to a
  ratio >= 4. pi = -dlog a / dlog T, sigma = dlog b / dlog T (linear-fit a, b). gamma_pred = -(pi+sigma)/(1+pi+sigma).
- Ratio: at each counted D, a(T*) / (eta* b(T*)) with a, b log-interpolated between slices; compare its
  geometric mean with (1+sigma)/pi.

## Verdict per (task, optimizer)
HOLDS iff all of: C1 NL <= 0.2 at both horizons and a, b > 0; C2 |gamma_pred - gamma_meas| <= max(0.05, 2 SE);
C3 measured ratio within 25% of (1+sigma)/pi. Otherwise FAILS, naming the criteria that failed. "No interior
optimum on the grid" or a, b <= 0 is a FAIL of C1 (no separable bias/thermal balance), reported as such.
Headline: DONE if (a) holds and (b) fails for both optimizers as predicted; NEGATIVE otherwise (stating which
prediction broke). No thresholds change after the main runs; deviations are listed in the report.
