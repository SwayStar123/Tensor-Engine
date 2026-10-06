# Weight-decay equilibrium with momentum

## What changed

`weight_decay_equilibrium` now distinguishes the per-step norm `U` from the long-run momentum-coherent size. Part (a)'s hypothesis is explicitly the per-step condition `<W_t,u_t> = 0`; momentum normally violates it because `u_t` contains directions already accumulated in `W_t`. Part (d) adds

\[
\|W_t\|^2=a^{2t}\|W_0\|^2+\eta^2U^2\sum_{p,q<t}a^{p+q}\rho_{|p-q|},\quad
K_a=1+2\sum_{d\ge1}a^d\rho_d,
\]

and `K_a = 1 + 2 kappa a r/(1-a r)` for geometric correlations. The exponent reading uses `U sqrt(K_a)`, the TUC norm for a linear filter. At fixed momentum this is O(1), so **no claim term or generated scaling rule changed**. The Lean identity derives this result from the vector recurrence and Gram hypotheses, with no `sorry` or new axioms; the targeted build succeeds. Generated schedules were regenerated.

A slow regression exercises shipped `EngineOptimizer` on fixed-seed float64 64x64 free matrices with pure Gaussian gradients: Adam beta1 0, 0.9, 0.99 and Muon momentum 0, 0.95. Predictions come from the executed transform's `momentum_filter`, `lag_correlation`, and refined Muon null correlation map. Equilibria must agree within 3%; Adam 0.9 must reject the per-step-only result by over 10x.

## Batch/duration audit

For transforms whose update is linear in the momentum buffer given its normaliser (SGD and Adam, where `v` is computed from raw gradients), `U sqrt(K)` is the injected-noise `sqrt(tau)`. Hence `ratio=tau/2`, and `sde_weight_decay`'s `wd=tau-lr` is consistent.

For transforms that normalise after the momentum filter (Muon / normalised momentum), normalisation fixes the per-step norm and `U sqrt(K) ~ eta/sqrt(1-beta)`. When the SDE schedule has `1-beta ~ tau`, the long-run injected noise does not shrink with `tau`; therefore the SDE rules, not only their weight-decay rule, do not describe these transforms. This remains OPEN and is recorded in findings. No SDE rule was changed.

Part (b) remains the exact momentum-free/per-step result. If its `U` is read as the per-step norm in a correlated process, its weight decay is off by the correlation inflation `K`; the correlated-step reading instead uses `U sqrt(K)`.

## Checks (real final output lines)

- Weight-decay tests excluding slow: `54 passed, 5 deselected in 6.96s`
- Targeted Lean build (`lake build TensorEngine.Proofs.SchedulesWd`): `Build completed successfully (8928 jobs).` with no `sorry` warning.
- Claims scan (`python -m pytest tests/test_claims.py -q -k "sorry or axiom or stale" --basetemp=.pytest-tmp/wd-momentum`): `55 passed, 113 deselected in 6.18s`. This scan does not establish that the Lean proof compiles.
