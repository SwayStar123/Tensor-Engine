# Weight-decay equilibrium with momentum

## What changed

`weight_decay_equilibrium` now distinguishes the per-step direction norm `U` from the long-run step
`eta U sqrt(K_a)`. Part (a)'s hypothesis is explicitly the per-step condition `<W_t,u_t> = 0`; momentum
normally violates it because `u_t` contains directions already accumulated in `W_t`. Part (d) adds

\[
\|W_t\|^2=a^{2t}\|W_0\|^2+\eta^2U^2\sum_{p,q<t}a^{p+q}\rho_{|p-q|},\quad
K_a=1+2\sum_{d\ge1}a^d\rho_d,
\]

and `K_a = 1 + 2 kappa a r/(1-a r)` for geometric correlations. TUC means total update contribution
(Kosson et al.). The hypotheses now state the required stationary Toeplitz Gram from step zero,
`E<W_0,u_j> = 0`, and pure-noise/training caveat. The generated identity also composes the general limit with
the geometric form. At fixed momentum the factor is O(1), so **no claim term or generated scaling rule changed**.
The Lean proof has no `sorry` or new axioms; generated schedules were regenerated.

A slow regression exercises shipped `EngineOptimizer` on fixed-seed float64 64x64 free matrices with pure Gaussian gradients: Adam beta1 0, 0.9, 0.99 and Muon momentum 0, 0.95. Predictions come from the executed transform's `momentum_filter`, `lag_correlation`, and refined Muon null correlation map. Equilibria must agree within 3%; Adam 0.9 must reject the per-step-only result by over 10x.

## Batch/duration audit

For transforms whose update is linear in the momentum buffer given its normaliser (SGD and Adam, where `v` is computed from raw gradients), `U sqrt(K)` is the injected-noise `sqrt(tau)`. Hence `ratio=tau/2`, and `sde_weight_decay`'s `wd=tau-lr` is consistent.

For transforms that normalise after the momentum filter (Muon / normalised momentum), normalisation fixes the per-step norm and `U sqrt(K) ~ eta/sqrt(1-beta)`. When the SDE schedule has `1-beta ~ tau`, the long-run injected noise does not shrink with `tau`; therefore the SDE rules, not only their weight-decay rule, do not describe these transforms. This remains OPEN and is recorded in findings. No SDE rule was changed.

Part (b) remains the exact momentum-free/per-step result. If its `U` is read as the per-step norm in a correlated process, its weight decay is off by the correlation inflation `K`; the correlated-step reading instead uses `U sqrt(K)`.

## Checks (real final output lines)

- `python -m pytest tests/test_weight_decay.py tests/test_claims.py tests/test_claims_schedules.py -q -m "not lean"`:
  `247 passed, 54 deselected in 95.11s (0:01:35)`
- `python -m pytest tests/test_weight_decay.py -q -m slow -k momentum`:
  `5 passed, 54 deselected in 69.70s (0:01:09)`
- `lake build TensorEngine.Proofs.SchedulesWd`:
  `Build completed successfully (8928 jobs).`
