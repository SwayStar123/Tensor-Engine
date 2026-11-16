I need to know whether the Newton–Schulz quintic used by the Muon optimizer has a positive-definite mean linear response ("susceptibility") to independent-entry Gaussian gradient noise. A scaling engine derives Muon's batch-size and duration learning-rate rule only where this holds; today it is a stated premise with numerical support. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample (with rigorous enclosures) and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

## Setting
- **Setting.** p(t) = 3.4445t − 4.7750t³ + 2.0315t⁵ (exact decimals), q = p∘p∘p∘p∘p. For G ∈ ℝ^{m×n} with thin SVD U diag(s) Vᵀ and ε ≥ 0, Φ(G) = U diag(q(s_i/(‖G‖_F+ε))) Vᵀ.
- **Facts you may use:**
  - q > 0 on (0,1], q(t) ≥ (17/25)t on [0,1], q′(0) = a⁵ ≈ 484.9.
  - q′ takes both signs; for example q′(1/√2) ≈ −1.88 and q′(1/2) ≈ −5.44.
  - Φ is odd, bi-orthogonally equivariant, and 0-homogeneous with ε co-scaled.
- **Law.** G has independent entries G_ij ~ N(0, V_ij), V_ij > 0. Sign flips make J = d/dμ E Φ(μ+G)|₀ diagonal in the E_ij basis, with j_ij = E[Φ(G)_ij G_ij]/V_ij = E[DΦ(G)]_{ij,ij}.
- **Numerics (no negative found):**
  - V_ii = 1, V_ij → 0 on n×n: j₁₂·√n ≈ 0.87√n, positive up to n = 4096.
  - Every 0/1 support-pattern limit on 2×2, 2×3 and 3×3 is positive.
  - Random arrays over 12 decades: nothing significant.
- **Already proved:** n·v_i·j_i ≥ c₀ E[W_i/(R+ε)] for row sums. Hence positivity for one-sided Kronecker (V_ij = a_i) and for vectors.
- **Ask:**
  - Prove j_ij > 0 for all m, n, V and ε ≥ 0, or at least for V_ij = a_i c_j.
  - Give an explicit lower bound on √(ΣV)·j_ij in terms of m, n and ε/√ΣV.
  - Suggested route: as the variances separate in scale, j_ij tends to E over the support-pattern law of a divided difference of t·q(t) in t², or of q′ / q(t)/t, against unimodal densities. Prove positivity of every such limit, then interpolate.
  - Otherwise, give a counterexample with rigorous enclosures.

