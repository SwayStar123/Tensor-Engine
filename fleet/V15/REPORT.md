# F200-V15 report: Muon's Newton-Schulz quintic, stationary response vs per-entry SNR

**Verdict: DONE.** All preregistered criteria P1-P4 pass (`summary.txt`, `curves.png`, `results.json`; `PREREG.md`
was pushed first, commit dfb50bd). Step level, open loop, no tuning, the engine's own `orthogonalise`, `polar` and
`Momentum.NESTEROV.step`; 2048 samples per point, one seed.

## What S1 and S2 are
The executed Nesterov filter Y_t = g_t + mu M_t has taps w_0 = 1 + mu, w_j = mu^(j+1). S1 = sum w_j = 1/(1 - mu) = 20
is the gain on the signal; S2 = sum w_j^2 = 12.1564 is the gain on the noise variance (R_0 of
`docs/research/adam_sde_theorem.md` s.7). So momentum multiplies the per-entry SNR by S1/sqrt(S2) = 5.736.

## Results (flat-spectrum signal, n = 64; r = E<A, O(Y)> / ||A||_*)
| | slope, theta_eff 0.01-0.1 | slope, 10-100 | plateau r(100) | crossover theta_eff |
|---|---|---|---|---|
| quintic, mu = 0 | 0.9996 | -0.016 | 0.688 | 0.96 |
| quintic, mu = 0.95 | 0.9994 | -0.016 | 0.689 | 0.97 |
| polar, mu = 0 | 1.0006 | 0.001 | 0.9995 | 1.18 |
| polar, mu = 0.95 | 0.9983 | 0.001 | 1.0004 | 1.18 |

- Noise-dominated: response proportional to theta, so the local lr exponent in B is 0.50 (0.498-0.505 up to theta_eff 0.24).
- Signal-dominated: saturated, exponent 1.00 from theta_eff ~ 4 (polar) / ~ 20 (quintic).
- Crossover at theta_eff ~ 1 and width-independent: quintic 0.90 / 0.96 / 1.00, polar 1.18 / 1.18 / 1.18 at n = 16 / 64 / 128.
- Constants: the mu = 0.95 curve equals the mu = 0 curve at theta S1/sqrt(S2) to 0.3% at every point (tolerance 1%).
  Rescaling by S1 alone misses by 71%, by the plain-EMA ratio 6.245 by 8.4%. In raw theta the crossover with
  momentum is therefore at sqrt(S2)/S1 = 0.174: momentum widens the saturated range of B by S1^2/S2 = 32.9.
- Controls: exact polar shows the same two regimes, so the transition is not a Newton-Schulz artefact.

## Not predicted, seen
- The quintic overshoots: r peaks at 0.796 near theta_eff = 1.8, then falls to its plateau 0.688 = p^5(n^-1/2 = 1/8),
  the band's lower edge (lo = 0.68). Its local exponent exceeds 1 there (up to 1.055); polar is monotone.
- Exploratory rank-one signal (n = 64, no pass/fail): crossover at theta ~ 0.12-0.15 (about n^-1/2, one size only),
  low-theta slope 0.90-0.92 over the same window (already bending), and a ragged quintic curve between
  theta 0.3 and 1 (0.57, 0.96, 0.69, 1.07). A concentrated signal saturates at a much smaller per-entry SNR.

## AutoP's 'lr ~ B'
AutoP is not in `docs/papers/`; the claim is taken as quoted in the task. At step level it holds only on the
saturated branch (theta_eff >~ 4). Below theta_eff ~ 0.25 the exponent is 1/2, and between them it runs from 1/2 to 1.
Which branch a real layer is on depends on its gradient's spectrum and on mu, not only on B.

## Limits
- Open loop: synthetic stationary gradients, no weights, no training; 'lr ~ B^e' is the drift-per-sample reading
  e = 1 - (1/2) dlog r/dlog theta, not a measured transfer.
- Mean response only; the fluctuation (integrated covariance) was not measured.
- P4 is exact in theory (the filtered gradient is Gaussian with mean S1 A and entry variance S2/theta^2), so it checks
  the executed filter and its constants rather than a new approximation.
- Implementation deviations from the prereg: the momentum chain runs the engine's step on the signal and on unit
  noise separately and adds them (linear filter; asserted equal to a direct run on G_t to 1e-10), sharing one noise
  chain across the grid and across the three rescalings. The first attempt (fresh chains per theta) was too slow and
  was stopped before producing momentum numbers; the mu = 0 curve it printed matched this run's to 0.4%.
- Extra packages installed to import the engine: scipy, highspy, sympy, matplotlib.

Reproduce: `PYTHONPATH=. python fleet/V15/run.py fleet/V15/results.json`, then
`python fleet/V15/analyze.py fleet/V15/results.json fleet/V15`.
