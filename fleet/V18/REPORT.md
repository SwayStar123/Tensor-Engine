# F200-V18 report: NEGATIVE

The init Gram replay does not predict depth coherence at T = 20 within the preregistered bands: 0/6 cells pass in
the default arm (P1), 0/6 in the zero-init last-map arm (P2). Estimator controls pass 18/18 (P3). Table: `results.md`.

| arm | L | rho_T pred | rho_T | rho_V pred | rho_V | beta pred | beta |
|---|---|---|---|---|---|---|---|
| default | 4 | 0.43-0.48 | 0.13-0.15 | 0.70-0.73 | 0.53-0.54 | 1.5-1.9 | 0.48-0.49 |
| default | 32 | 0.43-0.46 | 0.17-0.18 | 0.80-0.82 | 0.62-0.64 | 1.1-1.3 | 0.41-0.43 |
| zero (kappa_C) | 4 | 0.89-0.91 | 0.70-0.73 | | | | |
| zero (kappa_C) | 32 | 0.88-0.89 | 0.72-0.73 | | | | |
| same_init | 4 / 32 | 0.74-0.82 | 0.66-0.77 | 0.72-0.80 | 0.66-0.75 | 1.7-2.5 | 0.56-0.63 |

- The replay over-predicts everywhere, in the same direction on all 18 cells: rho_V by 0.16-0.19 (default), the
  zero arm's rho_T by 0.16-0.20, beta by 2.7-3.8x. chi is 0.98-1.02, so the miss is not the write's nonlinearity in
  the replayed weights: the first step's direction does not persist for 20 steps.
- What holds: the F1 law rho_T = rho_V beta / (1 + beta) with measured inputs (default L = 32: 0.63 x 0.42 / 1.42 =
  0.19 vs 0.17-0.18), and rho_V is roughly flat in L (0.54 at 4, 0.63 at 32). No trivial predictor (rho at init,
  0, 1) meets the band in the default or zero arm either.
- At L = 32 rho_T and rho_V sit 20+ null sd above the random-sign null; at L = 4 only 2.3-2.5 (few blocks).

## Limits
- One untuned lr (1e-3), one fixed batch per seed, base width only. The loss fell 6.0 -> 1.4-2.5 in 20 steps, so
  the runs are far from the linear regime the replay assumes; a smaller lr may pass and was not tried.
- Z1, chi and kappa_C are this task's operational readings (PREREG.md), not repo definitions.
- The zero arm zeroes the last maps by hand; the engine's rules were derived for the nonzero init.
- Controls are estimator-level (copies = 1, orthogonalised = 0, exact) plus a same-init-layers run; no exact
  run-level rho = 1 or rho = 0 construction was built, since that needs graph edits.
- `same_init` fails only on beta (rho_T within 0.09, rho_V within 0.08).

## Reproduce
`pip install -e '.[torch]'`, `python tools/build_core.py` (elan, libgmp-dev, libuv1-dev), then
`python fleet/V18/run.py predict | measure | report` (about 3.5 min each on 4 cores).
