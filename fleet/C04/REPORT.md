F200-C04 | DONE | L2 CORRECT; L4 and L5 CORRECT UNDER ADDED HYPOTHESIS (hypotheses to pin in the statements, no wrong step)

Wall: ~4 min. Master bbf02df. No engine edits. Derived independently first; numerics in `check.py` (output: `check_output.txt`).

## L2 — CORRECT

Statement: m ≥ 0, 0 < E m, E m² < ∞; f ≥ 0 nondecreasing, g = f(m)/m nonincreasing on m > 0, E f(m) > 0. Then K(f(m)) ≤ K(m).

Proof (size-biased μ ∝ m dP, Chebyshev twice). With no atom at 0: E f = Em·E_μ g, E f² = Em·E_μ[f g], E m² = Em·E_μ m.
- f up, g down: E_μ[f g] ≤ E_μ f · E_μ g.
- m up, g down: E_μ f = E_μ[m g] ≤ E_μ m · E_μ g.
So E_μ[m g²] ≤ E_μ m (E_μ g)² (uses g ≥ 0), which is the claim.

Gap in the proof idea, closed: an atom p = P(m = 0) with a = f(0) > 0 is invisible to μ. It still holds: the extra terms need a²p(Em)² ≤ 2ap·Em·Em²·E_μ g, i.e. a ≤ 2 E_μ m E_μ g, true since E_μ m E_μ g ≥ E_μ f ≥ a. The Lean proof needs this case (or f(0) = 0).

Both shape hypotheses are needed (m ∈ {1,2}: f = m⁻³ gives 1.605 > 1.111; f = m² gives 1.36 > 1.111). f must be a deterministic function of m. 20,000 random cases: max K(f) − K(m) = −1e-13.

## L4 — CORRECT UNDER ADDED HYPOTHESIS

Write X = M_{j-1}, Y = c²|e_j|²/n, Z = 2c⟨S_{j-1}, e_j⟩/n, so M_j = X + Y + Z. The flip fixes X, Y and negates Z.
- Mean: E Z = 0, so E M_J = A_0 + Σ b_j, b_j = E Y_j. Correct as stated.
- Second moment: E[(X+Y)Z] = 0, so E M_j² = E(X+Y)² + E Z². Cauchy–Schwarz gives Z² ≤ 4XY (θ = 1); isotropy gives E Z² = (4/n) E[XY]. Then E M_j² ≤ ‖X‖² + (2+4θ)‖X‖‖Y‖ + ‖Y‖² ≤ (‖X‖ + (1+2θ)‖Y‖)². Induction is additive; no (1+2/n)^L.

Hypotheses the statement must carry:
1. β_j = ‖Y_j‖_{L2} = (c⁴ E|e_j|⁴)^{1/2}/n (a fourth moment), not b_j. With b_j the bound is unproved (and false in general: X = 0).
2. θ = 1/n needs isotropy **conditional on S_{j-1}**: E[e_j e_jᵀ | S_{j-1}] ∝ I. Unconditional isotropy fails: e = ξ·a·S_0, n = 2, a = ½ gives ‖M_1‖ = 1.601 > 1.5; θ = 1 holds (1.75).
3. The flip preserves the joint law with S_{j-1} (and c_j if random). A tied draw breaks even the mean (E M_2 = 4 vs 2).
4. S_0, e_j ∈ L⁴.

Exact enumeration (n = 2, J = 5, 1024 paths): mean identity to 1e-12; 7.518 ≤ 9.678.

## L5 — CORRECT UNDER ADDED HYPOTHESIS

Δf = (|x|² + c)⁻⁴ [(24 − 4n)|x|² − 4nc]. So Δf ≤ 0 everywhere iff n ≥ 6 (c ≥ 0); the heat-semigroup argument (∂_t u = ½ E Δf ≤ 0) gives E f(x+b) ≤ f(x). Algebra correct.

Hypotheses to state:
1. b centred, independent of x, covariance σ²I (any σ).
2. c = 0: f = |x|⁻⁴ is singular; take c ↓ 0 by monotone convergence (or state c > 0). n = 6, c = 0 has the closed form ratio 1 − e^{−μ}(1+μ), μ = |x|²/2σ² (matches the series).
3. n = 5 violation is real but not everywhere for c > 0: Δf > 0 only where |x|² > 5c. Ratios: 1.40 (c = 0), 1.25 (c = ½); Monte Carlo 1.061 ± 0.002 vs quadrature 1.061.

Useful generalisation for the lead: for b ~ N(0, Σ), tr(Σ∇²f) ≤ 0 everywhere iff tr Σ / λ_max(Σ) ≥ 6. So "n ≥ 6" is really effective rank ≥ 6; an anisotropic n = 8 case (effective rank 2.4) violates it (1.078 ± 0.0003).

n ∈ {6, 7, 12}: max ratio ≤ 1 on the whole grid.
