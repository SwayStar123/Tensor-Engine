# Per-group O(1) learning-rate constants (external analysis, 2026-10-12)

Source: a gpt-6-astra-pro run on "what sets the per-group base constants, and is one scalar left after the
parameterization?" Fixed-feature / quadratic models only (not the feature-learning μP limit); the transformer
measurements (vector +1.1 vs predicted −2.7 octaves, readout, W_v/W_o/W_k, Muon/HyperP factors) are not explained.

## Results

- **Not universal.** Two coordinates, noiseless, Adam's first direction (1,1), targets (a,b): any fixed rate ratio
  (s1,s2) leaves loss (s2 a − s1 b)²/(2(s1² + s2²)) that no scalar removes. Optimal relative constants are task
  statistics; with a degenerate loss (θ1 + θ2 − y)² they are not even identifiable.
- **The statistic is the residual-weighted spectrum** μ = ½ Σ_i λ_i A_i δ_{λ_i} (task error per curvature mode), not
  the Hessian spectrum, gradient RMS or token frequencies. Exact risk for an additive-noise quadratic with fixed
  preconditioner: R_T(c) = ∫(1 − cλ)^{2T} dμ + (c/B) ∫ (1 − (1 − cλ)^{2T})/(2 − cλ) dν. No fixed finite set of
  moments works for every horizon; for first-step Adam no fixed set of noise moments suffices (sign thresholds).
- **Horizon exponents are data dependent.** With μ([0,x]) ~ M x^α: c*_T ~ (αCB/D)^{1/(α+1)} T^{−α/(α+1)}, so group
  ratios drift as T^{p_h − p_g}; at a fixed token budget the batch factor is common to all groups.
- **Embeddings:** with Zipf frequencies p_j ~ j^{−ζ} and residual A_j ~ j^{−r}, α = (ζ + r − 1)/ζ; the frequency law
  alone does not fix the constant. Tuning-free per-token estimator: rate B/n_j (n_j the token's exposure count).
- **Tracking mechanism** (candidate for large vector / readout constants): a group whose conditional optimum moves
  (Δθ_g* = −H_gg^{-1} H_{g,−g} Δθ_{−g}) wants gain √(q/r) instead of log T / T. Toy numbers (q/r = 0.01, T = 488)
  give 3.6 octaves; confirmed in genuine Adam simulations (ratio 10–20 at T = 512, shared-rate loss penalty ~25%).
  Not shown to be the transformer's mechanism.
- **A shared adaptive schedule can still be optimal:** curvature-normalised θ ← θ − ĝ/(λ_g (t+1)) is minimax for
  Gaussian location in every group at once, although the groups' best constant rates differ. An lr-free method
  should estimate per-group geometry, not recover the best constant-rate vector.

## Consequence for this project

Exponents (the engine's job) and constants (task statistics) separate cleanly; the engine's scope is unchanged. The
lr-free hypothesis is restated in `CLAUDE.md`; the decisive test is todo P1 "Tracking test for the vector constants".
Open (follow-up asked): width limits of these statistics in a feature-learning μP model, endogenous tracking demand,
and an lr-free optimizer with a guarantee against per-group-tuned constants.
