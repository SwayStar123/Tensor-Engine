# First optimizer steps on structured Gaussian gradients: the Stein coherence ratio's fluctuation term, hard-edge spectral maps, softmax-routed experts, and AdaMuon in the proportional regime

## What this is for

I'm building a scaling engine that derives, from a network's computation graph, the per-parameter rules (init scale, learning-rate multiplier, Adam ε, ...) that make hyperparameters transfer across width, batch size and training length. It never fits constants: everything comes from theory with stated assumptions and certified numerics.

For matrix optimizers, the engine needs first-step constants of a spectral or entrywise transform U = T(G) applied to a structured Gaussian gradient G. The constants are the gain ⟨G, U⟩, the size ‖U‖_F, the action ratio, the sign agreement, and a "Stein coherence ratio". The engine used to read them off one seeded random draw. It now uses deterministic equivalents (free probability: a four-scalar transform system for the double-scattering law, with exact zero-atom bookkeeping), which were checked against Monte Carlo. Four pieces are still missing, and they are what this prompt asks for. The results will be implemented in the engine and later formalised in Lean 4 + Mathlib.

Please give the complete theory and construction, as far as it goes. Be ambitious: prove general theorems, reduce as far as the structure allows, and give algorithms with their costs and finite-size error statements. Go beyond the targets where the mathematics leads. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply, not in attached files.

## The gradient law

- A weight matrix of shape m × n is used at K = B·T positions: B sequences of T positions, sequence-major.
- Its gradient is G = Δ Xᵀ, where:
  - Δ = R^{½} Z₁ Γ^{½} (m × K) and X = C^{½} Z₂ S^{½} (n × K);
  - Z₁ and Z₂ are independent, with i.i.d. N(0, 1) entries;
  - R (m×m) and C (n×n) are PSD feature covariances, flat or with declared spectra;
  - Γ and S (K×K) have the block form I_B ⊗ E + 11ᵀ ⊗ F, giving within-sequence and between-sequence correlation of uses.
- Shapes range from m, n ∈ [2, 10⁴] and K ∈ [1, 10⁶], with all aspect ratios.

## Known results (refereed; quote freely)

1. **Spectral law.** The limiting singular-value law of G/‖G‖_F follows from a four-scalar transform system (double scattering), with an exact zero atom when K < min(m, n) or rank is deficient. A use spike (between-sequence correlation) produces an outlier at the predicted location.
2. **Moments.** The Frobenius variance and the exact second Wick moment are known. Polynomial spectral statistics get computable finite-size corrections by Wick contraction.
3. **Hard edge.** At m = n = K the smallest singular values follow the hard-edge law. E Σ s^{−2} is finite at fixed size (4/35 in one checked case), and its tail indices match 1/a.
4. **Partial divergence.** For normalised Newton–Schulz, F(G) = U p(Σ/‖G‖_F) Vᵀ with p = q^{∘5} and q(t) = 3.4445t − 4.7750t³ + 2.0315t⁵. The partial divergence D_jl = Σ_i ∂F_ij/∂G_il has explicit formulas (Daleckii–Krein) and a certificate, checked against finite differences of the executed iteration to 3e-8.
5. **The Stein coherence ratio.**
   - With H = M^{½} XᵀDX M^{½} for a PSD block-form M, the ratio is R = K tr(H²)/(tr H)².
   - E[R] can be infinite, even for flat profiles at m = n = K = 16. The divergent mass there is below 7.5e-6. At 4×4 and 6×6, the denominator tr H ≤ 0 has probability 9.4% and 0.70%, and the tail index of R is ½.
   - The quantity the engine actually needs is the **ratio of expectations** K·E tr(H²)/(E tr H)², which is always finite.
   - Replacing H by its mean E H gives a quantity 10% low at K/n = ¼, 31–36% low at K ≈ n, and 40–60% low for K > n. The missing part is the fluctuation term E tr((H − E H)²).
   - An independent-input formula overshoots the target by 1.2–4.4×.
6. **Row and column normalisation, Adafactor, Sinkhorn, sign agreement and action ratios** have exact or proved equivalents.
7. **AdaMuon**, U = NS5(Sign G), has a gain limit that holds within 2% at m = 2048 for small isotropic K. Its size² limit is right as m → ∞ but reached only to 74% (d = 3) and 52% (d = 4) at m = 8192.
8. **Routing.**
   - For top-k routing with normalised weights over positive scores, there are exact finite-(N, k) integrals: condition on the (k+1)-th order statistic, then Laplace-transform the normaliser.
   - With signed normalised scores, E y² is infinite for every k ≥ 2 (tail index ≈ ½).

## Targets

1. **The Stein ratio of expectations.**
   - Give a deterministic equivalent, with a finite-size error statement, of the fluctuation term E tr((H − E H)²) for the model above (normalised NS5, block-form Γ, S, M).
   - Is there a second-order (two-resolvent) equivalent, given that D depends on X through G? If not, give a certified bracket on K·E tr(H²)/(E tr H)² tighter than the mean-only lower bound and the independent-input upper bound.
   - Do the same for polar (p(t) = 1), Shampoo and SOAP's inverse roots, and NorMuon.
2. **The Stein denominator.**
   - Characterise when E tr(XᵀDXM) ≤ 0 or tr(XᵀDXM) ≤ 0 can occur with M ≠ Γ.
   - Prove a bound on the left tail P(tr H ≤ 0) that decays in (m, n, K), explicit enough for the engine to state "the divergent mass is below ε".
3. **Shampoo at the hard edge.**
   - For s ↦ s^p with p < 0, at the finite real double-Wishart law at m = n = K, give the exact E Σ s^{2p} for −½ < p < 0. It is finite at fixed size, while the limit integral diverges for p ≤ −⅓.
   - Give the leading correction to the deterministic equivalent away from the hard edge, as a function of the distance to squareness.
   - Say when the size of a negative-power spectral map is infinite at finite size, so the engine refuses exactly there and nowhere else.
4. **Routing with a softmax denominator** (Switch-style).
   - Scores s_e = e^{z_e}/Σ_{all e′} e^{z_e′}, z i.i.d. N(0, σ²) (and correlated across positions with a declared correlation). Top-k selection, unnormalised weights w_e = s_e, output y = c Σ_{e∈S} w_e Y_e.
   - Give exact finite-(N, k) formulas, with certified quadrature, for E y², E|y|, E y⁴ and for the derivative factors with respect to z, including the off-selection derivatives through the denominator. This extends the order-statistic integrals by a Laplace variable for Σ_all e^{z}.
   - Also give the cross-position correlation of y.
5. **AdaMuon in the proportional regime.**
   - For U = NS5(Sign G) with K/m → κ ∈ (0, ∞): is there a deterministic equivalent for the spectrum of Sign(G)/√(mn) and its overlap with G?
   - If not, give a counterexample to the Gaussian-equivalence model Sign G ≈ αG/σ + independent noise in this regime, and the strongest certified bracket on AdaMuon's gain and size.
   - Also give a finite-m certificate for the size² limit at small K that is informative at m ≤ 8192.
6. **Error statements per observable.** For each observable (gain, size, action ratio, sign agreement, Stein ratio) and each transform, give the finite-size error of its deterministic equivalent: proved where possible, otherwise the rate with its exact assumption. A single blanket rate such as O(1/min(m, n, K)) is false under strongly correlated uses, where one shared rank-one component dominates and the effective dimension is the number of sequences. Give the correct effective dimension and the correction for that regime.
