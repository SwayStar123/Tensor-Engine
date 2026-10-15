# Adam feature learning beyond the first step

External, unverified (gpt-pro 2026-10-15; raw text `external/2026-10-15a:staged/results/q4_adam_multistep.txt`).
Setting: one example, f = (1/n) Σ A_i φ(Z_i), both layers trained by bias-corrected Adam (ε outside the root),
φ ∈ {ReLU, GELU, SiLU}.

- **Signed bound refuted.** The signed projected update S_t = E[A φ'(Z) · Adam(H)] can vanish at step 2 (S_1 > 0, S_2 = 0)
  under an actual quadratic loss with g_2 ≠ 0, so no positive signed lower bound relative to step 1 exists.
- **Mean-square movement is nondegenerate.** For every second loss derivative g_2, E_2 ≥ c* E_1 and F_2 ≥ c* E_1
  (E: incremental, F: cumulative feature movement) with an explicit c*(β1, β2, ε/|g_1|, η) > 0. Mechanism: a small new
  gradient leaves the old momentum moving; a large one acts through the trained readout. For every finite t, E_t > 0
  and F_t > 0 for every gradient history: readout learning puts a positive-square term η_A Σ β^(t-r) λ_r p_r²/d_r into
  the hidden momentum. The certified probability can be tiny (nondegeneracy, not a practical constant).
- **General criterion.** With v_{t,s} the feature-space response to historical gradient s (secant Jacobian times the
  Adam preconditioner) and K_t their temporal Gram, E‖ΔΨ_t‖² = α_tᵀ K_t α_t: nonzero iff the Adam-history weights α_t
  are not in ker K_t. Sufficient: visible innovation ‖(I − Π_{<t}) v_{t,t}‖² > 0. For one fixed input the
  input-coordinate contraction cannot cancel; for minibatches and deeper layers the coordinate sum must be taken before
  squaring, and uniform constants are not implied by Gaussian init.
