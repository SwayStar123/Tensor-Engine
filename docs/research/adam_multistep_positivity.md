# Adam feature learning after step 1 (external proof, 2026-10-12)

Source: a gpt-6-astra-pro run on the self-contained statement of todo P0.11.6 (one-hidden-layer μP, fixed input
dimension d, executed bias-corrected Adam with ε/n). Not yet formalized; the cusp coefficient below was reproduced
independently (contrast 28.5124 at δ = 1e-5 vs 4C = 28.515625).

## Setting and recursion

Row i: U ∈ R^d, v ∈ R iid N(0,1); p = ξ/√d, a_j = |p_j|, σ² = ‖p‖²; h = U·p, f = (1/n) Σ_i v_i φ(h_i).
θ_s = ℓ'(f^{s-1}) (deterministic in the limit), θ_1 ≠ 0. Bias-corrected weights
α_{su} = (1−b1) b1^{s−u}/(1−b1^s) (α_{su} = 1[u=s] at b1 = 0), β_{su} = (1−b2) b2^{s−u}/(1−b2^s).
Scalar Adam map A_s(z_{1:s}) = Σ_u α_{su} z_u / (sqrt(Σ_u β_{su} z_u²) + ε). Rescaling the moments by n and n²
cancels every n (including ε/n), so with c_s = θ_s v^{s−1} φ'(h^{s−1}), d_s^v = θ_s φ(h^{s−1}):

  U_j^s = U_j^{s−1} − η A_s(p_j c_{1:s}),   v^s = v^{s−1} − η A_s(d^v_{1:s}),
  Δh_t = −η Σ_j a_j² Σ_{s≤t} M̂_s / (a_j ν̂_s + ε)   (M̂, ν̂ the corrected moments of c).

Bound: |A_s| ≤ R_s := (Σ_u α_{su}²/β_{su})^{1/2} (weighted Cauchy–Schwarz), so every coordinate and v move by at
most |η| Σ_s R_s and |Δh_t| ≤ |η| ‖p‖_1 Σ_s R_s.

## Theorem (B = 1, every finite t)

Assume η ≠ 0, ε > 0, 0 ≤ b1 < 1, 0 < b2 < 1, p ≠ 0, θ_1 ≠ 0, any finite later θ_s, φ Lipschitz with bounded
measurable φ', and φ(x)/x → 1, φ'(x) → 1 as x → +∞ (ReLU, exact GELU, SiLU). Then P(Δh_t ≠ 0) > 0 and
0 < E[Δh_t²] < ∞.

Proof.
1. Large-preactivation limit. Start the row at h^0 = H, v^0 = z, H → ∞, z bounded. Then h^{s−1} = H + O(1),
   θ_s φ(h^{s−1})/H → θ_s, and with Q_s = sqrt(Σ_u β_{su} θ_u²) > 0, d_s = Σ_u α_{su} θ_u / Q_s, k_s = Σ_{u≤s} d_u:
   v^s → z − η k_s, c_s → C_s(z) = θ_s (z − η k_{s−1}), and Δh_t → F(z) = −η Σ_j a_j² Σ_s m_s(z)/(a_j ν_s(z) + ε)
   locally uniformly in z (m_s, ν_s the corrected moments of C).
2. Let r = min{s ≥ 2 : θ_s ≠ 0} (r = t+1 if none). k_{r−1} = sgn(θ_1) Σ_{s<r} α_{s1}/sqrt(β_{s1}) ≠ 0, so
   C_r(0) = −η θ_r k_{r−1} ≠ 0 and ν_s(0)² ≥ β_{sr} C_r(0)² > 0 for s ≥ r: every term with s ≥ r is real analytic
   near z = 0 (b2 > 0 keeps the nonzero gradient in every later second moment).
3. For s < r only θ_1 is nonzero: the early part is E(z) = −η θ_1 z Σ_j a_j² Σ_{s<r} α_{s1}/(ε + a_j |θ_1| sqrt(β_{s1}) |z|)
   = L z + C z|z| + O(|z|³) with C = η θ_1 |θ_1| ε^{-2} (Σ_j a_j³) Σ_{s<r} α_{s1} sqrt(β_{s1}) ≠ 0. The jump of F''
   at 0 is 4C ≠ 0, which the analytic later terms cannot cancel, so F ≢ 0.
4. Pick F(z*) ≠ 0; uniform convergence gives an open set {h^0 ≥ H*, v^0 ∈ J} of positive Gaussian measure with
   |Δh_t| bounded below.

For Lean, use the four-point contrast `F(2δ) − 2F(δ) + 2F(−δ) − F(−2δ)`: it kills terms of degree at most two while detecting the nonzero `z|z|` cusp; bound the cubic remainder on a small interval.


Simpler bounds: t = 2 for all three activations via an explicit same-sign (or readout-flip) event, uniform in
b1, b2 and θ_2; ReLU for every t via the dead-unit event (h^1 < 0 freezes the row), c_t ≥ D²[Φ(2) − Φ(1)]
[Φ(D/2σ) − Φ(D/4σ)] with D = |η| Σ_j a_j²|θ_1|/(a_j|θ_1| + ε).

## Probes and batches

- Probe criterion (B = 1, tested input q = x/√d): E[(h^t(x) − h^0(x))²] > 0 iff Γ_ρ = Σ_{j : |p_j| = ρ} q_j p_j ≠ 0 for
  some magnitude ρ (Vandermonde over the distinct ρ²). Orthogonality q·p = 0 does not imply cancellation; equal-
  magnitude groups do.
- Batches: positivity is false in general. Repeated inputs reduce to B = 1 with derivative `f − ȳ`; at initialization, where the limit output is zero, this derivative is zero iff `ȳ = 0`.
  Distinct-input counterexample (d = 2, all three activations): inputs (1,1), (−1,−1), (2,2), (−2,−2), (1,−1),
  (−1,1), targets 1, −1, −1/2, 1/2, 1, −1, mean squared loss: using φ(x) − φ(−x) = x the row gradient lies in
  span(p), p ∝ (1,−1), so h^t(1,1) = h^0(1,1) a.s. for every t although its loss derivative stays −1/6.

## Follow-up: batches, depth, other optimizers (astra-pro, 2026-10-12)

Unverified external transcription: these results and proofs are reported by the source, but were not checked or formalized here.

- **Generic shallow batches.** For squared loss, any `B` and `d`, ReLU / GELU / SiLU, and `ε > 0`, the source states that every example's feature moves at every finite `t` for every later derivative history whenever `P(X, y) ≠ 0`. Here `P` is the product of all input coordinates and, over every nonempty `I ⊆ [B]`, the coordinates of `R_I = Σ_{b∈I} y_b ξ^b` and their pairwise differences of squares. This nonzero polynomial excludes a Lebesgue-null set and includes the six-input counterexample. The reported proof uses activation cones, a unique largest coordinate magnitude on the probe support, and large-preactivation tails; losses with `X`-free `∇_f L(0; y)` follow by Fubini.
- **Depth, `B = 1`.** At fixed depth with `ε > 0` and μP Adam gauge (`η_W = η/n`, `ε/n`), the source states that every hidden layer moves at every finite `t`, including histories with sign changes and exact zeros. The reported argument conditions Gaussian rows after earlier queries and invokes the memoryful Tensor Programs master theorem to identify the finite-width limit.
- **Deep batches.** The reported theorem assumes ridge independence and an active-input-span condition, satisfied by logistic loss with nonzero derivatives. Unrestricted squared loss remains open.
- **Other optimizers (`B = 1`).** The source reports all-history results for zero-`ε` Adam and SignSGD, and for Lion with ReLU and GELU. For SiLU, Lion is only generic-history: an exact eight-step tail cancellation at betas `(0.9, 0.99)` defeats the all-history tail argument, without showing cancellation in the executed network. For zero-`ε` Adam the probe criterion is `Σ_j q_j sign p_j ≠ 0`; thus `p = (1, 2)`, `q = (1, −1)` moves only when `ε > 0`.
- **Uniform bounds.** The source reports a history-uniform lower bound for sign-preserving histories and an all-history bound for ReLU. No data-uniform constant is possible: inputs `p ± δw` with targets `±1` have `c_t(δ) → 0`.

Reported engine consequence: Adam's hidden-layer feature-learning premise is generically positive at every layer for `B = 1` and for generic shallow batches, but its magnitude is data-dependent and can be arbitrarily small. This is not yet an engine theorem.
