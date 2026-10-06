# Weight-decay equilibrium with momentum

## What changed

`weight_decay_equilibrium` now distinguishes the per-step norm `U` from the long-run momentum-coherent size. Part (a)'s hypothesis is explicitly the per-step condition `<W_t,u_t> = 0`; momentum normally violates it because `u_t` contains directions already accumulated in `W_t`. Part (d) adds

\[
\|W_t\|^2=a^{2t}\|W_0\|^2+\eta^2U^2\sum_{p,q<t}a^{p+q}\rho_{|p-q|},\quad
K_a=1+2\sum_{d\ge1}a^d\rho_d,
\]

and `K_a = 1 + 2 kappa a r/(1-a r)` for geometric correlations. The exponent reading uses `U sqrt(K_a)`, the TUC norm for a linear filter. At fixed momentum this is O(1), so **no claim term or generated scaling rule changed**. The Lean identity was extended without `sorry` or new axioms, generated schedules were regenerated, and the calculus docstring now has the same reading.

A slow regression exercises shipped `EngineOptimizer` on fixed-seed float64 64x64 free matrices with pure Gaussian gradients: Adam beta1 0, 0.9, 0.99 and Muon momentum 0, 0.95. Predictions come from the executed transform's `momentum_filter`, `lag_correlation`, and refined Muon null correlation map. Equilibria must agree within 3%; Adam 0.9 must reject the per-step-only result by over 10x.

## Batch/duration audit (`e = 0`)

The existing test constructs `ratio=tau/2` algebraically and still passes, but it is **not physically consistent with the clarified long-run reading for Muon-like degree-zero transforms whose momentum filter precedes normalization**. Normalization fixes `U=Theta(1)`. With `1-beta=Theta(tau)` and `1-a=Theta(tau)`, the formula gives `K_a=Theta(1/tau)` and `U sqrt(K_a)=Theta(tau^-1/2)`, not `Theta(tau^1/2)`. The SDE lr `eta=Theta(tau^1/2)` then makes the actual long-run injected displacement Theta(1), so the fixed-radius ratio exponent is zero. This reading gives `wd=-lr`, while `sde_weight_decay` currently gives `wd=tau-lr` from `ratio=tau/2`.

Thus `test_sde_weight_decay_is_the_same_principle` checks coefficient bookkeeping, not this physical premise. Per the task, neither rule nor test was changed; the discrepancy is recorded for a separate SDE-rule decision.

## Checks (real final output lines)

- Slow shipped-optimizer regression: `5 passed, 1 warning in 333.68s (0:05:33)` (the warning was subsequently removed by detaching the sampled radius; no numerical logic changed).
- Weight-decay tests excluding slow: `53 passed, 5 deselected in 45.20s`
- `lake build TensorEngine.Proofs.SchedulesWd TensorEngine.Proofs.Schedules`: `Build completed successfully (8933 jobs).`
- `python -m pytest tests/test_weight_decay.py tests/test_claims*.py -q` was attempted, but the glob includes long trained-claims tests and produced no final summary before termination after extended inactivity. The full non-Lean suite was not feasible; no invented summary is reported.
