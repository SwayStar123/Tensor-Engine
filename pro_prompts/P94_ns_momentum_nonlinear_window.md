I need the nonlinear-response correction for the Newton–Schulz quintic applied to a momentum-filtered gradient, and the signal-to-noise window in which a linear-response learning-rate rule (lr ∝ √(B/D)) holds. A scaling engine derives that rule for the Muon optimizer and observed it holding only at long training durations under momentum 0.95. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample (with rigorous enclosures) and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

## The map
- **Setting.** p(t) = 3.4445t − 4.7750t³ + 2.0315t⁵ (exact decimals), q = p∘p∘p∘p∘p. For G ∈ ℝ^{m×n} with thin SVD U diag(s) Vᵀ and ε ≥ 0, Φ(G) = U diag(q(s_i/(‖G‖_F+ε))) Vᵀ.
- **Facts you may use:**
  - q > 0 on (0,1], q(t) ≥ (17/25)t on [0,1], q′(0) = a⁵ ≈ 484.9.
  - q′ takes both signs; for example q′(1/√2) ≈ −1.88 and q′(1/2) ≈ −5.44.
  - Φ is odd, bi-orthogonally equivariant, and 0-homogeneous with ε co-scaled.
- Susceptibility: for G ~ N(0, Σ), J_{Σ,ε} = d/dμ E[Φ_ε(μ+G)] at μ = 0. Proved: for a linear filter, the susceptibility of Φ applied to the filtered gradient is (c/√v)·J_{Σ, ε/√v}.

## Problem
- **Setting.** The map Φ is as defined above. Gradients g_t ~ iid N(μ, Σ). The update reads Φ(Σ_j w_j g_{t−j}) for a linear filter w; Muon uses Nesterov: w₀ = 1+β, w_j = β^{j+1}. Write c = Σw and v = Σw². The exact law is c·μ + √v·G.
- **Ask:**
  - Quantify the cubic term of E Φ(cμ + √v G) in μ: an explicit constant C₃(Σ, ε) with ‖E Φ − (c/√v)J_{ε/√v}μ‖ ≤ C₃(c‖μ‖/√v)³.
  - Give the resulting window of signal-to-noise ratio ‖μ‖/√trΣ in which the linear (√(B/D)) regime holds within 10%.
  - Compare β = 0.5 (c/√v = 1.31) with β = 0.95 (5.49).
  - Allow a slowly drifting μ_t (linear drift over the 1/(1−β) window) and give the bias it adds.
