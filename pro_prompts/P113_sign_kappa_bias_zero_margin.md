I need the finite-sample bias of the gain and curvature of a sign-descent step computed from a sample mean of V gradients, when many coordinates have near-zero population mean. A scaling engine extrapolates such estimates in V and must know whether a power series in V^{-1/2} exists. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

- **Setting.** G_i ∈ ℝ^D (i = 1..V) are i.i.d. with mean g ∈ ℝ^D, and their coordinates have smooth densities. The step
  is u = sign(Ḡ_V). For fixed vectors and matrices, let a_V = E[ℓᵀu] and b_V = E[uᵀMu]. Suppose the population means
  g_j have a density φ_g near 0 across coordinates (a mean-field family, D → ∞).
- **Give** the leading finite-V terms of a_V and b_V: show whether they are of order V^{−1/2} with coefficients set
  by φ_g(0) and the coordinate variances, and whether they cancel in κ_V = b_V/a_V.
- Give the correct extrapolation rule in V, or prove that none in powers of V^{−1/2} exists.

