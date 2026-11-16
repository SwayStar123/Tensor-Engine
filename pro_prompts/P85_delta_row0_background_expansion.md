I need sharp ε → 0 expansions, with explicit remainders, of the first-step gain contribution of one degenerate row of a gated delta-rule layer, when the step map is bounded (sign or damped Adam) and the training gradient has a regular background. A scaling engine computes this row by quadrature at the actual ε. It needs to know the correction's order and coefficient to decide whether the ε → 0 limit is ever usable, and what its error is. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit constants. If a target is false, give the counterexample and the corrected statement. Write everything in your reply; don't put proofs in attached files. If you settle the targets, go further: give the curvature analogue, E[(C K(s_H) d_H ψ(G))²]-type terms, under the same expansions.

## Setting
- **Dimensions and row map.** Fix d_k and d_v. The row output is Y = s v/√(ε + U s²), where:
  - U = ‖v‖²/d_v and v ~ N(0, σ_v² I_{d_v});
  - s = β q̂·k̂, with q̂ and k̂ independent and uniform on S^{d_k−1};
  - β = sigmoid(N(μ, τ²)), independent of q̂ and k̂.
- **The kernel.** Define K_{ε,u}(s) = ε/(ε + u s²)^{3/2}, so that ∂_s(s/√(ε + u s²)) = K_{ε,u}(s).
- **Heads.** In the width limit, heads are i.i.d. particles. Per head:
  - a class coefficient C ~ N(0, τ_C² I_K), independent of (s, U, v);
  - the held derivative K_{ε,U}(s_H)·d_H;
  - the training gradient G = Z′ + Σ_{r=1}^{m} Z_r K_{ε,U_r}(s_r) d_r, with Z_r = C·ℓ_r and Z′ = C·ℓ′ (the ℓ's fixed vectors in ℝ^K) and the d's bounded random multipliers with bounded densities, independent of the s's.
- **The step.** u = ψ(G), with ψ = id, sign, or t ↦ t/(|t| + ε_A) for a fixed ε_A > 0.
- **The quantity.** μ_ε = E[C K_{ε,U_H}(s_H) d_H ψ(G)], in two cases:
  - (a) s_H is independent of every s_r;
  - (b) s_H = s_1 (coincidence).

## Facts you may quote (proved)
- ∫K_{ε,u} = 2/√u, ∫|s| K_{ε,u} = 2√ε/u, ∫K_{ε,u}² = 3π/(8√(u ε)), and ∫s² K_{ε,u}² = π√ε/(8 u^{3/2}).
- For an ε-independent bounded Lipschitz φ and a density p_s that is C² near 0: E[K_{ε,u}(s) φ(s)] = 2 p_s(0) φ(0)/√u + (p″(0)/(2u^{3/2}))·ε log(1/ε) + O(ε).
- Damped Adam with coincidence and no background has a correction of order ε^{1/3}, and the isolated (no coincidence, no background) damped-Adam limit tends to 0 like ε^{1/3}.

## Targets
1. **Bounded ψ with a background** (sign and damped, ℓ′ ≠ 0). Prove that the first ε-dependent correction to μ_ε is Θ(ε^{1/3}) in both case (a) and case (b), and give its coefficient as an explicit integral. Numerically the fitted slope is 0.333 in both cases over ε = 10⁻⁴..10⁻¹⁰. Identify the crossover scale, heuristically |s| ~ (ε|Z|/|G_bg|)^{1/3}, and prove the remainder bound.
2. **ψ = id in case (b).** Give the ε^{−1/2} coefficient with U random, as an expectation over v, and the next term.
3. **Gate derivative.** Give the analogous expansions when the held derivative is s(1−β) (a sigmoid gate) instead of d_H. A heuristic says this gives order √ε.
4. **Limits.** Say for which (ψ, case) the ε → 0 limit of μ_ε exists, its value, and the explicit error at ε = 10⁻⁶ in terms of the model's parameters.
