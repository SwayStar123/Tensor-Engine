I need the cubic (first nonlinear) coefficient of the Newton–Schulz quintic's mean response to a signal in Gaussian noise, as a function of the signal matrix's singular-value spectrum. A scaling engine uses it to decide when Muon's update is in its linear-response regime. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

- **Setting.**
  - p(t) = 3.4445t − 4.7750t³ + 2.0315t⁵ (exact decimals), and q is p composed with itself 5 times.
  - For X ∈ ℝ^{m×n} with thin SVD U diag(S) Vᵀ: Φ(X) = U q(S/‖X‖_F) Vᵀ.
  - G has iid N(0, 1) entries.
- **Definitions.** For a unit matrix u with singular values s_i(u), let ℓ = ⟨u, G⟩, j = E⟨Φ(G), G⟩/(mn), and k(u) = ⟨E[Φ(G)(ℓ³ − 3ℓ)], u⟩ / (6j).
- **Ask.**
  - Express k(u) in terms of the singular values of u. Is it a function of Σ s_i⁴ alone plus constants in m and n?
  - Find its extreme values over unit u. Numerics at 8×8: k = −0.0082 for a Gaussian u, −0.0391 for a rank-one u; at 1×8 it is exactly −1/20.
  - Give the 10% mean-response window in a = ‖h‖, where the response is E Φ(h + G), as a function of the spectrum shape, with asymptotics for large m, n at fixed aspect ratio.
