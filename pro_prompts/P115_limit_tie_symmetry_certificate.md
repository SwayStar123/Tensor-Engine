I need a symmetry certificate showing that, for μP-initialised networks, sign descent's first-step expected gain is unchanged on data events where the leading gradient cancels only in the width limit (limit-only ties), and the resulting curvature formula. A scaling engine refuses these events until this is proved. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

## Common setting
- Width m → ∞, K classes, N training rows; depth and sequence length are fixed.
- μP initialisation: hidden weights i.i.d. N(0, σ²/fan_in); token embeddings i.i.d. N(0, 1).
- Readout R = (λ_R/m)Z with Z i.i.d. N(0,1). It is untied and used only at the output: f_i = R x_i.
- One first step on a hidden group h whose coordinates are indexed by width, by sign descent: θ ← θ − c·η_h·sign(g).
- On an independent held-out batch, at c = 0:
  - a = −dL_held/dc = −E[rᵀḟ] and b = d²L_held/dc² = E[ḟᵀHḟ] + E[rᵀf̈];
  - r = p − e_y and H = diag p − ppᵀ;
  - in the limit, r₀ = 1/K − e_y and H₀ = (I − 11ᵀ/K)/K.
- A *limit-only tie* is a positive-probability data event on which the leading gradient Σᵢ r₀ᵢᵀRJᵢ vanishes in the normalised m → ∞ limit but not at finite width.
- Known result. On tied coordinates the normalised gradient converges to O + E, and the limiting sign is sgn(O + E):
  - O = Σᵢ r₀ᵢᵀBᵢ is odd under R ↦ −R, where B is the readout contraction of the first hidden fluctuation;
  - E = Σᵢ(H₀Fᵢ)ᵀAᵢ is even, where F = lim √m·f_train and A is the leading readout contraction.
- With S_even = sgn E·1{\|E\| > \|O\|} and S_odd = sgn O·1{\|O\| > \|E\|}:
  - the change in mean gain is ΔEa = −E[r₀ᵀV(S_odd)], where V is the limiting tangent map;
  - it vanishes under an extra involution Y ↦ −Y that fixes E, r₀, V and the leading signs;
  - a counterexample to ΔEa = 0 is known when the held feature itself has an O(1) random scale Y_m = m^{-1/2}Σξ_j.

- Setting: the common setting, restricted to μP graphs in which every non-readout scalar contraction is (1/m)Σ (deterministic in the limit) and the output passes only through R.
- Prove or refute that on every limit-only tie, Y (√m times the first correction of the tie combination), conditioned on all law-of-large-numbers limits:
  - is a centred Gaussian;
  - is independent of the readout Gaussians;
  - enters the held tangent map V and the acceleration map Q only at o(1).
- Conclude that ΔE a = 0 and ΔE b = E[WᵀH₀W] + 2E[r₀ᵀQ(S_odd, S_even)], where W = V(S_even + S_odd) is the extra logit velocity from the tied coordinates.
- Determine which primitives preserve this property: softmax attention, RMSNorm/LayerNorm, residual sums, GELU/ReLU, masks.
- Give Γ = lim m·Cov(Y) through the identity m·Cov(M_a, M_b) = Cov(A_{1,a}, A_{1,b}) + (m−1)·Cov(A_{1,a}, A_{2,b}) for exchangeable width arrays. State what is needed beyond the Tensor Programs master theorem to compute it.
- If some μP primitive breaks the property, give the counterexample.

