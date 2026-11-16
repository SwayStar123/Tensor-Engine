I need sharp ε → 0 expansions of a boundary-layer integral that gives the first-step curvature contribution of one degenerate row (position 0) of a gated delta-rule layer under damped Adam. A scaling engine computes this row by quadrature and needs the expansion to decide when a limit form is usable. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

- **Setting.**
  - K_{ε,u}(s) = ε/(ε+us²)^{3/2}.
  - s has density p, even, C² near 0, p(0) = p0 > 0, with ω = ∫|p(s)−p0|/s² ds < ∞.
  - u > 0 fixed.
  - ψ(t) = t/(|t|+η), with η > 0.
  - a ~ N(0, σ_a²) and b ~ N(0, σ_b²), jointly Gaussian with correlation ρ, independent of s.
- **Quantity.** 𝒬_ε = E_{a,b} ∫ p(s) K_{ε,u}(s)² ψ(b + aK_{ε,u}(s))² ds.
- **Known (proved).** At fixed a ≠ 0,

  ∫pK²ψ(b+aK)² = I_2 − (2η/|a|)I_1 + (p0/√u)ε^{1/3}𝓘(a,b) + O(ε^{2/3}),

  with:
  - I_1 = ∫pK = 2p0/√u + O(ε log(1/ε));
  - I_2 = ∫pK² = 3πp0/(8√(uε)) + O(√ε);
  - 𝓘(a,b) = ∫_ℝ r(|x|^{-3}) dx, where r(t) = t²[ψ(b+at)² − 1] + (2η/|a|)t.

  E|a|^{-1} = ∞, so this cannot be averaged term by term.
- **Prove** the expansion of 𝒬_ε as ε → 0 through O(1), with explicit coefficients (expect ε^{-½}, log(1/ε) and constant terms) and an explicit remainder. Give the boundary-layer scale in a.
- **Then** do the same for E[CCᵀ d² ∫pK²ψ(C·L)²] with C ~ N(0, τ²I_K), L = ℓ′ + ℓ_1 dK, and d bounded independent.
- Label each claim proved, heuristic or numerical.

