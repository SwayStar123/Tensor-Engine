
## Follow-up: batches, depth, other optimizers (astra-pro, 2026-10-12)

Not formalized or checked here; numbers are the source's.

- **Generic shallow batches.** Squared loss, any B and d, ReLU / GELU / SiLU, ε > 0: every example's feature moves
  at every finite t for every later derivative history, whenever P(X, y) ≠ 0, where P is the product of all input
  coordinates and, over every nonempty I ⊆ [B], the coordinates of R_I = Σ_{b∈I} y_b ξ^b and their pairwise
  differences of squares. P is a nonzero polynomial, so the excluded set is Lebesgue-null; it is a sufficient superset
  (it contains the six-input counterexample). Proof: the cone version (activation cone I, P_1 = Σ_{b∈I} θ_{1,b} p_b
  nonzero with a unique largest |P_{1,j}| on the probe's support) plus the large-preactivation tail; the z|z|^m
  coefficients are dominated by the largest scale for large odd m. Any loss with X-free ∇_f L(0; y) works by Fubini.
- **Depth, B = 1.** Fixed depth, ε > 0, μP Adam gauge (η_W = η/n, ε/n): every hidden layer moves at every finite t,
  for any later history including sign changes and exact zeros (b2 > 0 keeps the update sensitive across zero
  stretches). Mechanism: Gaussian conditioning on earlier queries leaves a fresh nondegenerate Gaussian per new
  query; forward / backward induction keeps each new activation and backward signal outside the span of the old.
  Identification of the finite-width limit rests on the memoryful Tensor Programs master theorem.
- **Deep batches:** proved under ridge independence and an active-input-span condition that holds for logistic loss
  (nonzero derivatives); the unrestricted squared-loss statement is open.
- **Other optimizers (B = 1):** zero-ε Adam (a jump replaces the cusp; probe criterion Σ_j q_j sign p_j ≠ 0, so
  p = (1, 2), q = (1, −1) moves only for ε > 0), SignSGD (integer-walk identity) for all histories; Lion for all
  histories with ReLU and GELU, generic histories for SiLU (an exact eight-step tail cancellation at betas (0.9, 0.99)
  blocks the all-history tail argument; the executed network is not shown to cancel).
- **Uniform bounds.** Sign-preserving histories: c_t ≥ p_0 D_*² for all t with p_0 ≈ 0.02037; ReLU: an all-t bound
  for any history. Generic data cannot give a uniform constant: inputs p ± δw with targets ±1 give c_t(δ) → 0.

Engine consequence: the first-step-and-later feature-learning premise behind Adam's hidden-layer rules holds
generically, for every layer at B = 1 and for generic shallow batches; its size is data dependent and can be
arbitrarily small, so it is a positivity statement, not a Θ(1) constant.
