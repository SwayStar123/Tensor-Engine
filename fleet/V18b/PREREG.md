# F200-V18b preregistration (written before any trained-model number was computed)

Base: master bbf02df. No engine edits; scripts only in `fleet/V18b/`. Prior run: `fleet/V18` (init-only replay, NEGATIVE).

## Claim under test
A trained model at T decomposes as rho_T = kappa_C S_C + chi, with rho_V = kappa_C e_C / (e_C + e_F) and an inner-map
coherent share of (r/pi) / (1 + r/pi) for a sign step, r / (2 + r) for a linear step.

**The derivation text (its section 6) is not in the repo** (searched master, `pro-answers`, every `fleet/*` branch).
The readings below are this task's operational readings, fixed here. Every Gram block is committed (`raw/*.npz`), so
another reading can be recomputed without a rerun.

## Setup (shipped path)
`experiments.depth_coherence.build("transformer", "A", "adam", L, seed)` (`deep_transformer`, `GraphModel` +
`EngineOptimizer`, Adam, d_model 64, float64), one fixed batch per seed (`make_batch("transformer", 8, 1000 + seed)`),
full-batch steps. L in {4, 32}; base lr in {1e-3 (V18's), 1e-4}; seeds {0, 1, 2}; snapshots at T = 20 and 100 of one
run. 12 runs, 24 snapshots.

## Vectors (per residual write u; n = 2L writes: attention and MLP of each layer; stream metric, training batch)
- U_u: the write at T. I_u: the write with u's own branch parameters at init, at the trained stream.
- M_u (the replay): the write with only u's **last map** at init, everything else trained: the init last map applied
  to the trained features. C_u = U_u - M_u (last-map change on trained features). F_u = M_u - I_u (init last map on
  the feature change its own inner maps made). U = I + F + C, V = U - I = F + C.
- Stored: the 4n x 4n Gram of [I, F, C, D] (D_u = U_u(T + 1) - U_u(T), the next step's write change), the Gram of
  [U(0), D(0)] and its cross block with [I, F, C]; per write the redraw null below; losses.
- Gram ratio of a family X: kappa_X = sum_{u != u'} <X_u, X_u'> / ((n - 1) sum_u |X_u|^2). rho_T = kappa_U,
  rho_V = kappa_V, e_X = sum |X_u|^2, S_C = e_C / sum |U|^2, chi := rho_T - kappa_C S_C, split by Gram block
  (II, FF, 2 IF, 2 IC, 2 FC, each off-diagonal sum over (n - 1) sum |U|^2) and by layer.
- Separation profile: mean cosine of the layer-summed X_l, X_l' at each |l - l'|, X in {U, V, C, F, I}.
- Inner-map coherent share of a write: 1 - E|s W' dx|^2 / |F_u|^2, dx the feature change entering the last map and
  W' an independent redraw of the init last map at its Frobenius norm (4 draws): the part of F the last map's own
  correlation with dx carries. Pooled by write kind (energy-weighted). For one sample this equals the stated formulas
  when r = fan_in / fan_out of the last map and half the units are active (my check; MLP r = 4: sign 0.560, linear
  0.667; attention r = 1: 0.241, 0.333).

## Criteria (every snapshot)
- G0 controls. Closure: U = I + F + C and the chi split sums to chi (1e-9); F_u equals s W_0 dx (1e-6 relative).
  Share estimator, clean: F replaced by an independent redraw's image gives pooled share within 0.05 of 0. Planted:
  dx = W_0^T g, g Gaussian, gives fan_in / (fan_in + fan_out) within 0.05.
- G1 (rho_T): the chi blocks containing I vanish: |chi_II + 2 chi_IF + 2 chi_IC| <= 0.05, so
  rho_T = kappa_C S_C + chi_FF + 2 chi_FC. Each block's closed-form random-sign null sd is reported.
- G2 (rho_V): |rho_V - kappa_C e_C / (e_C + e_F)| <= 0.05.
- G3 (share): Adam is a sign-type step: the pooled share of each write kind within 0.10 of (r/pi) / (1 + r/pi).
  The distance to r / (2 + r) is reported.
- Reported, not gating (no stated prediction to gate on): Z1(t) = e_D(t) / e_I(t) at t = 0, 20, 100; retention
  e_V(T) / (T^2 e_D(0)); the cosine of D(0) with V(T); beta = e_V / e_I; the F1 law; separation profiles; chi by layer;
  whether the trivial predictors rho_V = kappa_C and rho_V = 0 meet G2's band.

Verdict: DONE if G0-G3 pass on all 24 snapshots; NEGATIVE if G0 passes and any of G1-G3 fails; BLOCKED if G0 or a run
fails. No band changes after the first measured number. A crash-only smoke run (L = 2, 2 steps, numbers not read)
precedes the real runs.
