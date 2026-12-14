# P485: forward tolerances for θ-feedback on the quantitative Dyck record

Goal: close the gaps that block formalising P484's Theorem 3 (θ-smooth scalar feedback on the Dyck region) on top of
the formalised quantitative Theorem 1′ (P483). Give complete proofs; where a claim below is false, give a
counterexample and the corrected statement.

## Setting (as formalised)

Simple usage graph, K vector instructions, L scalars interleaved in program order. A moment is
θ_ℓ = Ave_{c_ℓ} ψ_ℓ(u_i; θ_{<ℓ}) over rows of earlier steps. A scalar map is θ_ℓ = Φ_ℓ(θ_{<ℓ}). Gates are
φ_k(z; θ_{<k}). Convention II scales apply. ν is the minimum width. θ*(n) is the population recursion at the ratios
of the profile n, and θ̂ is the executed (empirical) one. Size ρ(n) = Λ(n)/π(n) ≥ 1:
- Λ = 1 + Σ of the refocusing-tree monomials of the first K instructions;
- π = the smallest positive population pivot, capped at 1.

Formalised for L = 0 (P483 §14, Theorem 1′), with ε = ν^{-3/8}:
- a parameter cube of dimension p = 2K + 2;
- the local sampling events (projected-floor fluctuation bound, uniform over the cube);
- the leverage event, diag P ≤ ½;
- the induction record. At step k it holds slope, scale and Gram records with errors B_k ρ^{c_k} ε · span, where
  span = refocusSum + floorScale. Each step is checked by five test functions on the cube, and B_k, c_k depend on the
  program and the test envelope only.

The good event has probability ≥ 1 − K'ν^{-s} for ρ^{c₀} ≤ √ν / C₀. Every θ-free claim of P484 §§4, 8, 10 is
referee-accepted in this form.

P484 handles θ with a backward tolerance recursion (§12, (63)–(64)) and an explicit constant (68).

## Questions

(G1) **Forward tolerance.** Run the P483 step claim at step k with tolerance e_k. Take e_0 = ν^{-3/8}, nondecreasing:
e_{k+1} = max(e_k, max over moments at time k+1 of C_m ρ^{c_m} e_k, max over maps of ω_ℓ(C_θ ρ^{c_θ} e_k)), where ω_ℓ
is a continuity modulus of Φ_ℓ near the centres. Assume e_K ≤ min(r_θ, (2ρ^c)^{-1}), with r_θ the inactivity /
θ-neighbourhood radius. Prove that every step record (B_k, c_k, e_k) and the θ record |θ̂_ℓ − θ*_ℓ| ≤ e_{k(ℓ)} hold on
the good event, or show where this fails. Confirm or refute each of the following:
- (a) B_k, c_k are independent of ε (homogeneity).
- (b) Weakening earlier records from e_j to e_k ≥ e_j is all the step uses.
- (c) A θ̂ displacement Δ enters the slope record as poly(ρ)·(Δ/r_θ)·span, and the scale and Gram records as
  poly(ρ)·Δ/r_θ (the analogues of P484 (56), (58)), when gates and tests are C^L mixed in θ with polynomially bounded
  derivatives.
- (d) The local-floor thresholds and leverage gaps do not depend on ε.

Then prove the D_R conclusion: with constants uniform on D_R, e_K(ν) → 0 uniformly as ν → ∞. This gives Theorem 3
(every order s, fixed ε, on D_R) with an existential ν₀(ε) in place of (68). Also state the ρ-polynomial version
(Theorem 3′) when every Φ_ℓ is Lipschitz with polynomial constants. Say which size it needs: is ρ / r_θ right?

(G2) **One parameter block.** Does any step of P484 §§10–13 evaluate the sampling bound (51)/(52) at a test parameter
η different from the executed gate parameter? If every use substitutes η = θ̂ or η = θ* together with x = x̂ or
x = x*, the cube can carry one θ block, giving p = 2K + 2 + L rather than 2K + 2 + 2L. Confirm or give the step.

(G3) **Necessity in Lemma 3.1, short route.** This would replace P484 §5. On D_R, bound the active density by
∏_{j∈act}(2πℓ_j)^{-1/2}, and the tails by μ_n(‖u‖ > T) ≤ M/T. Then
μ_{n_h}{|φ(·;θ*(n_h))| > δ} ≤ M/T + c·λ_act{‖u‖ ≤ T, |φ(·;θ*(n_h))| > δ} → 0, by dominated convergence on the ball,
using continuity in θ and λ_act{φ(·;η) ≠ 0} = 0. Hence pivot(n_h) → 0. Is the upper density bound valid given only
the floors ℓ_j and no upper bound on the means? If not, give the minimal fix.

(G4) **Active set.** P484 (F3′) defines the active coordinates inductively. Confirm that, under the dichotomy,
act := {j : ∃ n ∈ D_R, pivot_j(n) > 0} is the same set, and that every j is then either zero on all of D_R or floored
uniformly on D_R.

Deliver proofs at the level of P483/P484, with each constant's dependence stated.
