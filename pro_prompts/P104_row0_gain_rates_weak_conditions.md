I need the convergence rate of a boundary-layer gain integral, from the first-step gain of one degenerate row (position 0) of a gated delta-rule layer under sign descent or damped Adam, when standard anticoncentration or moment conditions fail. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

## Common definitions
- **Setting.**
  - K_{ε,u}(s) = ε/(ε+us²)^{3/2}.
  - s has density p, even, C² near 0, p(0) = p0 > 0, with ω = ∫|p(s)−p0|/s² ds < ∞.
  - u > 0 fixed.
  - ψ(t) = t/(|t|+η), with η > 0.
  - a ~ N(0, σ_a²) and b ~ N(0, σ_b²), jointly Gaussian with correlation ρ, independent of s.

- **Setting.**
  - K, p and ω as above; ψ ∈ {sign, t/(|t|+η)}.
  - u = U random, Gamma(ν, λ) density (ν = d_v/2), independent of everything else.
  - The coincident gain is μ_ε = E[V ∫ p K_{ε,U}(s) ψ(b + aK_{ε,U}(s)) ds], with (V, a, b) random and V bounded.
  - Known: μ_ε = μ_0 + ε^{1/3}Γ + O(ε^{5/12}) when E|a|^{-5/6} < ∞ and ν > 1, where:
    - μ_0 = E[V(2p0/√U) sign(a)];
    - Γ = E[V p0 J(b, a, U)];
    - J = −(2 sign(a)/√U)|b/a|^{2/3} 1{ab<0}, averaged over damped noise for Adam.

  A counterexample with a ~ X² gives order ε^{1/4}.
- **Prove** the order of μ_ε − μ_0 when Pr(|a| < t | b, U) ≍ t^γ near 0, for γ ∈ (0, 1]. The conjecture is ε^{min(1/3, γ/2)}, with a log at γ = 2/3. Give the coefficient at the critical exponent.
- **Prove** the order when ν ∈ (½, 1], where E U^{-1} = ∞.
- **Also do the independent case.** There the gain is E[V(∫pK_{ε,U_H})(∫pψ(b + aK_{ε,U_1}))] and Γ involves E|a/b|^{1/3}. Treat Pr(|b| < t) ≍ t^{γ′}.
- Give explicit remainders and label each claim.

