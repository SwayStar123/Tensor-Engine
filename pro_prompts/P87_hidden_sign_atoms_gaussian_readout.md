I need a proof of how sign descent's first step behaves at a wide network's initialisation when the leading gradient of a hidden parameter group vanishes on a positive-probability data event (an exact-tie atom), and how that changes the expected gain and curvature of the held-out loss. A scaling engine refuses such groups until this is proved. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim
**proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the
counterexample and the strongest true replacement. Write everything in the reply; no attached files.

## Setting

Setting:
- Width m → ∞. Batch size B (N loss rows), K classes, depth and sequence length fixed.
- μP initialisation: hidden weights i.i.d. N(0, σ²/fan_in). Readout R = (λ_R/m)Z, Z i.i.d. N(0, 1), untied, read
  only at the output: logits f_i = R x_i(θ), with x_i the final features.
- One first step on a hidden parameter group h (all coordinates indexed by the width axis, e.g. an m × m matrix),
  sign descent: θ ← θ − c·η_h·sign(g).
- a = −dL_held/dc and b = d²L_held/dc² at c = 0, on an independent held-out batch:
  - a = −E[rᵀḟ] and b = E[ḟᵀHḟ] + E[rᵀf̈], with r = p − e_y and H = diag p − ppᵀ;
  - at the m → ∞ limit p = 1/K, r₀ = 1/K − e_y and H₀ = (I − 11ᵀ/K)/K.
- The "leading model" uses the leading gradient G = Σᵢ r₀ᵢᵀ R Jᵢ, where Jᵢ = ∂xᵢ/∂θ_e, with sign(0) = 0.
- An *exact-tie atom* is a data event of positive probability on which Σᵢ r₀ᵢᵀ R Jᵢ = 0 identically at every finite
  width. Example: N identical token sequences with label counts balanced, n_k = N/K for every k.

Conjecture:
- E a_true = E a_lead + o(1);
- E b_true = E b_lead + E[WᵀH₀W] + o(1);
- W, the limit of the held logit tangent's atom part, is odd under R ↦ −R and is a function of the training-logit
  fluctuation F = lim √m·f_train only. Then its Gaussian environment has dimension ≤ rank(C_train)(K−1).

Sketch to make rigorous or refute:
- the leading gradient is odd in R and the next-order atom term Σᵢ(H₀fᵢ)ᵀR Jᵢ is even;
- ∂f_held/∂θ is odd, so T_lead is even and W is odd;
- the cross acceleration R·D²x[u_lead, u_atom] is odd in each unit's own readout column, so it vanishes by the
  per-unit law of large numbers.

Also determine:
1. Exactly which groups keep the dimension bound. A counterexample is known: p shared scalar gates
   h_j = h₀ⱼ + Σθ_ℓ a_ℓⱼ with step η√m give W = −η·sign(A)·Σ|B_ℓ| with p + 1 Gaussian modes.
2. The O(m^{-1/2}) gain term E[a_true − a_lead] ≈ a₁/√m with a₁ = E[−(H₀F_held)ᵀW].

Numerical target to reproduce:
- one token, K = 3, B = 3, labels q = (0.5, 0.3, 0.2);
- x = tanh(h + ½) with h = W_eff·e, W_eff ~ N(0, 1/m), e ~ N(0, I_m) frozen; λ_R = 1; sign step η/m on W_eff, η = 1;
- predictions:
  - κ = ημ²λ_R·E tanh'(Z + ½), μ = √(2/π);
  - E b_lead = κ²(1 − 6q₁q₂q₃)/K = 0.0350 and E b_true = κ²/K = 0.0427;
  - W = −κPζ/‖Pζ‖ (ζ standard normal, P = I − 11ᵀ/K);
  - a₁ = 0.0178;
- Monte Carlo at m = 4096: 0.0349 ± 0.0001 and 0.0426 ± 0.0001.

