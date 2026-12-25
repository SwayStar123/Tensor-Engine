# F200-V18 preregistration (written before any coherence number was computed)

Base: master bbf02df. No engine edits; scripts only in `fleet/V18/`.

## Claim under test
The depth coherence rho_T of a pre-norm transformer's residual writes at T = 20 steps is predictable from one Gram
pass at init. Z1, chi and kappa_C are not defined in the repo; this file fixes the operational reading used here.

## Setup (shipped path)
`experiments.depth_coherence.build("transformer", "A", "adam", L, seed)`: `deep_transformer`, engine-derived rules
and branch multiplier, `GraphModel` + `EngineOptimizer`, base width (d_model 64), float64. One fixed batch per seed
(`make_batch("transformer", 8, 1000 + seed)`, 8 x 32 tokens), base lr 1e-3 (not tuned), T = 20 full-batch steps.
L in {4, 32}, seeds {0, 1, 2}. Unit = one layer (its attention + MLP writes summed, times the residual factor), in
the stream metric on the training batch. Gram ratio rho(X) = sum_{l != l'} <X_l, X_l'> / ((L - 1) sum_l |X_l|^2).

Measured at T: U_l = layer l's write; I_l = its write through its own init weights at the trained incoming stream;
V_l = U_l - I_l; rho_T = rho(U), rho_V = rho(V), beta = sum|V|^2 / sum|I|^2.

## Predictions (from init only; `predictions.json` is committed before `measure` runs)
One optimizer step from init gives d_theta. With every other weight at init, layer l's weights are replayed to
theta_0 + k d_theta_l and its write change read at the init stream: D_l (k = 1), R_l (k = T).
- Z1 = sum|D|^2 / sum|I_0|^2 (one-step write energy over init write energy).
- chi = sum|R|^2 / (T^2 sum|D|^2) (replay nonlinearity; 1 = linear).
- rho_V_pred = rho(R); beta_pred = T^2 Z1 chi; rho_T_pred = rho(I_0 + R).
  Also reported: the F1 law rho_V beta / (1 + beta).
- Zero arm (each write's last linear map zero at init, so I = 0 and rho_T = rho_V): kappa_C = rho(D), the Gram
  ratio of the first-step writes; prediction rho_T(T) = kappa_C.

## Criteria (all 6 cells, L x seed, per arm)
- P1 default arm: |rho_T - rho_T_pred| <= 0.10, |rho_V - rho_V_pred| <= 0.15, beta / beta_pred in [1/2, 2].
- P2 zero arm: |rho_T - kappa_C| <= 0.10.
- P3 controls (estimator, on each run's own trained V, so same law): L copies of one V_l give rho = 1 (1e-9);
  the V_l orthogonalised at their own norms give rho = 0 (1e-9); a 2000-draw random-sign null gives the spread
  against which rho_T and rho_V are z-scored.
- Run-level high-coherence construction (`same_init`: every layer starts from layer 0's init draw; same law per
  layer): reported with its own init-Gram prediction under P1's bands. It is not exactly rho = 1 (layers read
  different streams); no exact run-level rho = 1 or rho = 0 construction exists in the unedited shipped path.

Verdict: DONE if P1, P2 and P3 pass; NEGATIVE if P3 passes and P1 or P2 fails; BLOCKED if P3 fails or runs fail.
Also reported, not gating: whether the trivial predictors (rho at init, 0, 1) would have met P1 / P2's bands, since
a prediction that the trivial ones match is not informative. No band is changed after the first measured number.
