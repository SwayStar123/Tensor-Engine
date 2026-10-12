FOLLOW-UP RESULT TO RECORD AND ACT ON (astra-pro, 2026-10-12; unverified external transcription):

Record (tersely) in docs/research/attention_noncancellation.md:
- The covariance-based T2 is FALSE for nonlinear RMS-normalised inputs. Counterexample: K = 3, h = 8, |f|h = 0.05,
  linear loss D = 1, rows Y1 = A, Y2 = (R + 0.1B)/sqrt(1.01), Y3 = (R + 0.1C)/sqrt(1.01) (independent Rademacher per
  coordinate), RMS-normalised; S positive definite (λ_min = 0.01/1.01), unsaturated. sign(z_j) = R_j pathwise, so
  E(x_1^T sign z)² = n while γ²/w stays ≈ 0.2: the tested action is O(n), not O(n²). Measured ratio to the T2
  normalisation 0.072, 0.019, 0.0049 at n = 64, 256, 1024.
- What replaces HL: (i) a uniform empirical law over all coefficient vectors (halfspace VC argument; the realized
  backward coefficients may depend on everything); (ii) a surviving backward-relevant Gaussian innovation after
  conditioning on what downstream observed (value contrasts: residual covariance Ŝ − ŜP(PᵀŜP)⁺PᵀŜ; vanishes if
  downstream observes every value direction); (iii) a positive optimizer response, which is law- and
  history-dependent and NOT implied by covariance.
- Positive results: T1 for arbitrary signed uses from a Gram lower bound + fourth moment (no HL); value T2 pathwise
  for nonnegative inputs (F ≥ a/2 for ε ≤ αa/2) and for odd monotone nonlinearities of Gaussian preactivations with
  nonnegative correlations; explicit query/key T1/T2 constants when the residual reads X and the current values only
  through o; a fixed-loss all-finite-time theorem for frozen inputs (simultaneous Q/K/V Adam); a many-head theorem
  with the shared output projection (the combined output change -uᵀΔz ≥ c > 0 w.h.p.). Arbitrary Adam histories can
  cancel exactly (G2 = −β1 G1 gives U2 = 0). Open: changing inputs, multi-query, fully coupled training.
- Correct coherence object: F_U,t = E[A_t(Θ)²] / E[a_Θ r_U(Θ)], A_t = E_ν[X_t U_Θ(Z)], r_U = E_ν[U²] for the actual
  optimizer functional U (whole Adam history), aggregating all uses before the optimizer. The linear overlap
  Q_t = E[χ²/ω] equals it (up to 2/π) only for conditionally Gaussian coordinates. RMS normalisation does not centre:
  E[X_t U(G)] keeps the intercept term μ_t E U(G).

Engine action (this is coefficient correctness, P0):
- The engine's exponent reading (SIGN_UPDATE_COHERENCE, P_eff = S_qq w/γ² from covariance) is an assumption valid
  for conditionally Gaussian coordinates only. State it so in assumptions.py / the claim (non-Gaussian inputs: the
  covariance can be coherent while the sign action is incoherent), without special-casing attention.
- Add a probe that measures the optimizer-response fraction directly: apply the parameter's actual transform
  (calculus) to the summed gradient and measure (x_tᵀU/n)² against rms(U)² and S_qq, keeping the intercept. Test it
  on the counterexample above (must report incoherent, decaying like 1/n relative to n²) and on a Gaussian case (must
  agree with the linear probe up to 2/π at ε = 0).
