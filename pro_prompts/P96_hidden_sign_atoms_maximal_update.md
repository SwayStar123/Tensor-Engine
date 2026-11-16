I need a proof of how sign descent's first step behaves at a wide network's initialisation when a hidden parameter group's leading gradient vanishes on a positive-probability data event (an atom), at learning rates where every intermediate moves Θ(1) per step (maximal update). Under those rates a correction formula is numerically confirmed but unproved; a scaling engine refuses these groups until it is proved. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

- *Setting:* width m → ∞; batch B (N loss rows); K classes; readout R = (λ_R/m)Z with Z iid N(0, 1), untied and output-only. One sign step θ ← θ − c·η·sign(g) on a hidden group whose learning rate makes every intermediate coordinate move Θ(1) per unit c. Leading model: G = Σᵢ r₀ᵢᵀRJᵢ with sign(0) = 0, r₀ = 1/K − e_y, H₀ = (I − 11ᵀ/K)/K. a and b are the first and second c-derivatives of the held-out loss. F = lim √m P f_train.
- *Prove:*
  1. On a whole-group exact tie, the atom tangent has the form W = w(F) with w(F) = lim (1/m)Σⱼ bⱼ sign(qⱼᵀF). This should hold for width-indexed groups at any depth of a μP MLP or transformer, via Tensor Programs, with the backward field per unit as the local variable. Also prove Q = o(√m).
  2. Shared or pooled scalar groups have first-step tangent O(m^{-1/2}).
  3. For per-coordinate atoms (e.g. ReLU strata, where no whole-group tie exists): if Σᵢ(H₀Fᵢ)ᵀRJᵢ is not identically zero on atom coordinates, then E b_true = E b_lead + E[WᵀH₀W] + o(1) and E a_true = E a_lead + o(1).
- *Numerical references (m up to 4096):*
  - x = tanh(e + b), bias b trained, K = 2, B = 4, two tokens, label laws (.6, .4) and (.3, .7): ΔB = 0.0098, a₁ = 0.0100.
  - x = relu(e + b), K = 2, B = 3, same laws: ΔB = 0.0034, a₁ = 0.0095.
  - Scalar gates at step η: m·E[tangent²] = 6.55.

