# F200-V15 preregistration (written before any response measurement)

Master bbf02df. Step-level, open loop, no tuning, no fitted constant. Only smoke checks were run before this file:
the engine imports, `orthogonalise` timing, and the filter sums S1, S2 below.

## Objects (all the engine's, imported, not reimplemented)
- Quintic: `tensor_engine.newton_schulz.orthogonalise` (coefficients 3.4445, -4.7750, 2.0315; K = 5; eps 1e-7).
- Exact polar control: `tensor_engine.newton_schulz.polar`.
- Momentum: `calculus.Momentum.NESTEROV.step`, mu = `ORTHOGONAL_MOMENTUM` = 0.95 (Y = g + mu M, M <- mu M + g).
- S1 = sum_j w_j = 1/(1-mu) = 20: the filter's DC gain (what the signal is multiplied by).
  S2 = sum_j w_j^2 = (1+mu)^2 + mu^4/(1-mu^2) = 12.1564: the filter's noise power R_0
  (`docs/research/adam_sde_theorem.md` s.7). Both recomputed from `Momentum.NESTEROV.filter` taps.

## Synthetic gradient
G_t = A + (sigma/sqrt(B)) Z_t, Z_t iid N(0,1) entries, float64, n x n. Per-entry SNR theta = rms(A) sqrt(B) / sigma
(set rms(A) = 1, so the noise entry std is 1/theta; theta^2 is proportional to B).
- Primary signal: flat spectrum, A = sqrt(n) Q, Q a fixed Haar orthogonal matrix. Primary n = 64; n = 16, 128 secondary.
- Exploratory signal (no pass/fail): rank one, A = u v^T with +-1 entries.

## Measured
r(theta) = E <A, O(Y)> / ||A||_* at stationarity, O in {quintic, polar}. Variance reduction fixed in advance: the
control variate O(Y - E Y) (mean zero since both maps are odd and the noise symmetric), i.e. r = E <A, O(Y) - O(Y0)>/||A||_*.
- mu = 0: 2048 iid draws per theta.
- mu = 0.95: 512 independent chains, 300 burn-in steps, sampled at steps 300, 400, 500, 600 (2048 samples).
- Grid: theta_eff in 10^{-2 .. 2}, 17 log-spaced points, where theta_eff = theta for mu = 0 and
  theta_eff = theta S1/sqrt(S2) (= 5.736 theta) for mu = 0.95.
- Local lr exponent e(theta) = 1 - (1/2) dlog r / dlog theta (keep lr r(theta(B)) / B fixed: the drift per sample).

## Predictions and pass criteria (flat signal, n = 64, both maps unless said)
- P1 noise-dominated: log-log slope of r over theta_eff in [0.01, 0.1] in [0.95, 1.05] (=> e = 1/2, lr ~ B^1/2).
- P2 signal-dominated: |slope| < 0.05 over theta_eff in [10, 100] (=> e = 1, lr ~ B^1); polar r(100) > 0.97;
  quintic r(100) inside the engine's band [lo, hi] of claim `newton_schulz_band`.
- P3 crossover: theta_x = (plateau r(100)) / (low-theta slope r/theta at 0.01), the asymptotes' intersection,
  lies in [1/3, 3] in theta_eff units; and within a factor 1.5 across n = 16, 64, 128.
- P4 constants: r_{mu=0.95}(theta) = r_{mu=0}(theta S1/sqrt(S2)) at every grid point within max(4 combined SE, 1%).
  Falsifying alternatives that must fail this test somewhere: rescaling by S1 alone (20) and by the plain-EMA
  ratio sqrt((1+mu)/(1-mu)) = 6.245. So with momentum the crossover sits at theta ~ sqrt(S2)/S1 = 0.174.
- Controls: polar (must show the same two regimes: the transition is not a Newton-Schulz artefact); mu = 0 (above).

## Verdict rule
DONE if P1-P4 pass. NEGATIVE if any fails (reported with the number). AutoP is not in `docs/papers/`, so its claim
is taken as quoted in the task ('lr ~ B') and not attributed further: it is compared with e(theta), i.e. it holds
only where e = 1.
