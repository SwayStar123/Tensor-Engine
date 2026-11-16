I need a checkable bound on the remainder of three-width Richardson extrapolation for a smooth function of a sample mean. A scaling engine extrapolates particle estimates in the particle count V and must state when the remainder is below its estimable leading term. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

- **Setting.** T_V = F(Z̄_V), where Z̄_V is the mean of V i.i.d. bounded vectors in [−1, 1]^p, and F is analytic on a
  complex polydisc of radius r around θ = EZ with |F| ≤ M there.
- **Prove** explicit bounds |c_k| ≤ C(p, r, M)·ρ^k·g(k) for the coefficients of E T_V ~ Σ_k c_k V^{−k}, with g
  explicit (for example k!). Give the V beyond which the remainder of (T_{V/2}, T_V, T_{2V}) three-width
  extrapolation is at most the estimable term |c₂|/(4V²).
- Give a counterexample showing that the estimable term alone can underestimate the remainder at every V when the
  analyticity radius shrinks.

