I need the exact leading order of the cross-member correlation of a routed mixture-of-experts update under one sign-descent step at initialisation, in the many-member limit with a frozen embedding. A scaling engine uses it to state when the routed product's aligned gain is attained. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

## The model

**Setting.** A one-step routed model:
- stream x_p = E[:, t_p], E ∈ R^{D×V} with N(0, 1) entries; router rows N(0, 1/D); G_e, U_e ∈ R^{F×D} with
  N(0, 1/D) entries; B_e ∈ R^{D×F} with N(0, 1/F) entries; readout W ∈ R^{V×D} with N(0, 1/D) entries;
- y_p = Σ_{e ∈ top-k} φ(⟨r_e, x_p⟩) B_e(silu(G_e x_p) ⊙ U_e x_p);
- loss (1/P)Σ_p CE(W(x_p + y_p), c_p);
- one step θ ← θ − η sign ∇L on all parameters, selection held, η → 0;
- ρ the ratio of expectations of cross to (k − 1)× diagonal inner products of X_pe = Δφ_pe·Δv_pe.


## Problem

In this model at fixed D, F, P, V, with E frozen and N = k/κ → ∞, the reflection B_e ↦ −B_e makes each member's
first-order product odd given the loss gradients, so ρ₀(k) → 0.

**Give the exact leading order of ρ₀(k) and of ρ₀(k)(k − 1).** The logits grow like √k, so the softmax saturates.
Say whether near-tie tokens dominate.

Simulated values for the check (D = 2, P = V = 4, F = 2, κ = ½): ρ₀ = −0.006 ± 0.008 / 0.002 ± 0.002 /
0.0000 ± 0.0004 at k = 8 / 32 / 128.
