# The Stein coherence ratio of matrix-optimizer first steps through the conditional mean, square spectral maps' boundary term, AdaMuon at proportional width, and finite-size corrections for negative spectral powers

## What this is for

I'm building a scaling engine. It derives, from a network's computation graph, the per-parameter rules that make hyperparameters transfer across width, batch size and training length. It never fits constants: everything comes from theory with stated assumptions and certified numerics.

For matrix optimizers (Muon's five-step Newton–Schulz NS5, polar, Shampoo, SOAP, AdaMuon) the engine needs first-step constants of a transform U = F(G) of a structured Gaussian gradient G. They now come from deterministic equivalents (free probability). Four pieces remain, and they are what this prompt asks for. The results are implemented in the engine and later formalised in Lean 4 + Mathlib.

Please give the complete theory and construction, as far as it goes. Be ambitious: prove general theorems, give algorithms with costs and finite-size error statements, and go beyond the targets where the mathematics leads. **Bounds must be informative at practical shapes (m, n ≤ 10⁴).** Earlier answers gave Lipschitz-based certificates that were correct but vacuous there (L_h = 1.35·10⁷ for NS5), so say explicitly when a bound is vacuous and give a usable alternative. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply, not in attached files.

## The model

**Gradient.**
- G = ΔXᵀ, with Δ = R^{½}Z₁Γ^{½} (m×K) and X = C^{½}Z₂S^{½} (n×K).
- Z₁ and Z₂ are independent with i.i.d. N(0, 1) entries.
- R and C are PSD; Γ and S have block form I_B ⊗ E + 11ᵀ ⊗ F (within- and between-sequence correlation of uses).

**The NS5 map.**
- F(G) = U p(Σ/‖G‖_F) Vᵀ, with p = q^{∘5} and q(t) = 3.4445t − 4.7750t³ + 2.0315t⁵.
- The partial divergence is D_jl = Σ_i ∂F_ij/∂G_il.

**The coherence ratio.**
- H = M^{½}XᵀDX M^{½} for a PSD block-form M.
- The engine needs the ratio of expectations K·E tr(H²)/(E tr H)².

## Known results (refereed and executed; quote freely)

**1. Exact divergence.**
- D has an exact formula in the eigenbasis of GᵀG, including zero eigenvalues; it matches finite differences of the executed iteration to 1e-9.
- For R = I, Stein's identity gives E[D | X] = E[FᵀG | X]·A⁺ exactly, with A = XΓXᵀ. Given X, G has i.i.d. rows N(0, A).

**2. Finiteness of the ratio of expectations.**
- For NS5 it is finite iff rank R · rank(Γ^{½}S^{½}) > 2 (r·D is bounded).
- For s ↦ s^p with p ≤ 0 (polar at p = 0) it is finite iff 2(1 − p) < ν, with ν = min(a − r + 1, b − r + 1) for the double-Wishart shape parameters.

**3. Where the fluctuation is.**
- V = E tr H² − tr(EH)² splits into an inputs' part V_X = E tr(E[H|X])² − tr(EH)² and a signals' part V_Δ = E tr H² − E tr(E[H|X])².
- Monte Carlo: V_X/V lies between 0.32 and 0.80 across shapes (flat 16³: 0.46; 8³: 0.32; 16×8×32: 0.80; 24²×8 at between-sequence correlation 0.95: 0.37).
- The mean-only value tr(EH)² falls 10% short of the ratio at K/n = ¼, 31–36% at K ≈ n, and 40–60% for K > n.
- The radial correction factor c₂/c₁² is ≤ 1.07, so it is negligible.
- SGD's exact C₀ is +17% to +307% off for NS5 on correlated laws, because NS5 suppresses the shared direction.

**4. Square spectral maps.**
- For square G (active row rank = column rank ≤ K), the polar map and s^p (p < 0) jump across det G = 0.
- The distributional divergence is D_ae + 2v_nv_nᵀδ(s_n).
- Monte Carlo of the i.i.d. n×n case: E‖G‖_* − E tr D_ae = 0.798, 1.25, 1.88, 2.76, 3.94 at n = 1, 2, 4, 8, 16 (≈ √n).
- On engine-like laws the boundary term is 2–13% of E tr S_D, and per draw tr H² contains δ², so the ratio is infinite.

**5. AdaMuon, U = NS5(Sign G).**
- In the flat proportional regime, Sign G/√n has the spectral law of the surrogate W = (αG/√K + βE)/√n, with α = √(2/π), β² = 1 − 2/π and E independent N(0, 1). Moments j ≤ 4 match within 1% at 800³.
- NS5 of the surrogate reproduces AdaMuon's gain and size within 0.6% and 0.3% at m = n ∈ {256, 1024}, K ∈ [m/4, m].
- With a row spike carrying half of tr R, the surrogate is 1.1–2.9% off.
- At fixed K, the gain limit is known, but the size limit L_K is reached only to 16–82% at m = 2048.

**6. Negative powers.**
- For the real double Wishart with d = min(m, n, K) and e, f the other two dimensions, E Σ s^{2p} < ∞ iff −2p < ν.
- At p = −1 the free equivalent's relative error is exactly 1/((1 − 1/g_e)(1 − 1/g_f)) − 1, with g = e − d.

## Targets

1. **V_X through the conditional mean.**
   - Give an anisotropic deterministic equivalent of E[FᵀG | X] as a matrix function of A = XΓXᵀ, for the Wishart G | X with m rows and general R. Handle R ≠ I: the Stein identity changes there, so give its form.
   - Then give a deterministic equivalent of V_X, a second-order statistic of A and Q = XMXᵀ, with a finite-size error statement that is informative at m, n, K ≥ 16.
2. **V_Δ.**
   - Give a deterministic equivalent of V_Δ = E tr Var(H | X), the conditional variance of a spectral statistic of a Wishart matrix given X.
   - If that is out of reach, give a certified upper bound that uses p's actual polynomial structure and not a Lipschitz constant, informative at practical shapes.
   - Together, 1 and 2 give the ratio of expectations; state the combined equivalent and its error.
3. **Square maps.**
   - Give the exact expected boundary term E[Xᵀ 2v_nv_nᵀ δ(s_n) X] for block-form Γ, S, M, at finite size and as a deterministic equivalent.
   - Is there a finite Stein-ratio-like quantity for these maps (for example built on E[H | X] instead of H) that answers the same question: the expected coherent energy of the first step's function-space change? If so, give its equivalent. If not, prove it.
4. **AdaMuon at proportional K.**
   - Give deterministic equivalents for Σ_j p(s_j(W)/‖W‖_F)² and for the overlap ⟨G, U_W p(Σ_W/‖W‖)V_Wᵀ⟩ over the surrogate W (an information-plus-noise law).
   - Prove that Sign and the surrogate give the same limits for these two observables, with a rate.
   - Extend to a row covariance R with a spike carrying a fixed share of tr R. Give a corrected surrogate (for example Bussgang with row-dependent α_i, β_i) and its error.
   - Give a usable finite-m size statement at fixed small K.
5. **Negative powers at finite size.**
   - Give the leading 1/g correction to the free equivalent of (1/d)E tr(GGᵀ/norm)^p for general p ∈ (−ν/2, 0), in closed form (for example as an integral against the free law), with a remainder bound usable at g ≥ 8.
   - Extend it to block-form Γ, S.
