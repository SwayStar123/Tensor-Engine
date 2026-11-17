# The Ż sandwich uniformly in depth: every block's transposed uses at finite width n ≥ C L^p

Discharges: "random backward independence" (and the norm's "bounded radial share") at init along depth rays.

Please give complete proofs, at the rigour of a referee report, or explicit counterexamples. Label each part PROVED,
REFUTED (with the counterexample) or OPEN (with what you could show). State every extra hypothesis you need. Constants
must be explicit or at least independent of n, L and the block index. Conventions: 0⁻¹ = 0 and x/0 = 0;
"pseudo-Lipschitz" means |f(x) − f(y)| ≤ K|x − y|(1 + |x|^p + |y|^p).

## Setting

**Tensor Programs (NETSOR⊤+).** Spaces a = 1, …, A have dimensions n_a = r_a n (fixed ratios r_a > 0). Matrix w is
W_w ∈ ℝ^{n_{O(w)} × n_{I(w)}} with iid N(0, 1) entries, independent across matrices; ρ_w = r_{O(w)}/r_{I(w)}.
Instruction k uses matrix w(k) forward or transposed, on input x̃^k ∈ ℝ^{n_{in(k)}} with coordinates
x̃^k_j = φ_k((g^u_j)_{u<k, out(u)=in(k)}; μ), φ_k pseudo-Lipschitz, μ finitely many earlier scalar moments
(1/n_a) Σ_j ψ(rows); its output is g^k = n_{I(w)}^{−1/2} W_w x̃^k (forward) or n_{I(w)}^{−1/2} W_wᵀ x̃^k (transposed).
Initial vectors have iid Gaussian rows independent of all matrices. Write q_k = n_{in(k)}/n_{I(w(k))},
h_k = n_{in(k)}/n_{out(k)}, a_k = √(q_k h_k); for a transposed use q = h = a = ρ_w.

**Limit row map (P39, corrected rectangular form; given).** For each space a, ξ^{(a)} = (ξ_k)_{out(k)=a} is standard
Gaussian, independent across spaces. Recursively in k: X_k = x̃^k with g^u replaced by Z_u and moments by their limits;
within the class of k (same matrix, same orientation) Γ_{ku} = E[X_k X_u], L* its Cholesky factor (0⁻¹ = 0),
λ_k = 1/L*_kk, res_k = X_k − Σ_{u<k, same} L*_ku dir_u, dir_k = λ_k res_k; c_tk = E[ξ_t res_k] for earlier uses t of the
opposite class; γ_s = λ_s(L*_ss ξ_s + √h_s Σ_{t<s, opp} c_ts dir_t);
Z_k = √q_k (Σ_{s<k, same} L*_ks γ_s + L*_kk ξ_k) + a_k Σ_{t<k, opp} c_tk dir_t.
Split Z_k = Ẑ_k + Ż_k, Ẑ_k = √q_k Σ_{s≤k, same} L*_ks ξ_s.

## Given results (proved for a FIXED finite program as n → ∞; you may use them)

- **Master theorem.** (1/n_a) Σ_j ψ(rows of space a) → E ψ(Z) in probability for pseudo-Lipschitz ψ, zero pivots
  allowed; moments may enter φ_k when the limit map is continuous at the limit moments (e.g. an RMS denominator with a
  positive limit).
- **Total identity.** Ż_k = a_k Σ_{t<k, opp} E[ξ_t X_k] dir_t, in every order.
- **Ordered sandwich.** If every forward use of w precedes every transposed use of w, then for a transposed use k:
  Ẑ_k is independent of the forward directions of w and E Z_k² = ρ_w Q + ρ_w² P, Q = E X_k²,
  P = Σ_{t fwd use of w} E[ξ_t X_k]² ∈ [0, Q]; so ρ_w Q ≤ E Z_k² ≤ ρ_w(1 + ρ_w) Q, both ends sharp.
- **Radial share.** If y feeds only linear consumers w_1, …, w_J (forward) and the gradient at y is G = Σ_w Z_{k_w},
  then s = E[GY]²/(E G² E Y²) ≤ 1 − Π_{distinct w}(1 + ρ_w)⁻¹, sharp, and cos²(g, y) → s when E G² E Y² > 0.
- **Without ordering** the lower bound fails (square W: Wᵀ, then W on an input built from Wᵀ, can cancel); after a
  training step the ordered lower bound fails too (one SGD step on ½‖Wᵀx‖² gives limiting ratio 2/5). Out of scope here.

## The depth program

Width n, depth L, hidden ratio r > 0 fixed, B streams (positions × batch, no mixing between them). Initial vectors
h_0^{(b)} ∈ ℝ^n with iid N(0, Σ_0) rows (Σ_0 ∈ ℝ^{B×B} fixed, positive definite), readout vectors v^{(b)} likewise.
Block l = 0, …, L − 1, for each b (stream index dropped):

  u_l = h_l / √(ε + ‖h_l‖²/n)  (ε ≥ 0),  a_l = n^{−1/2} W_1^{(l)} u_l ∈ ℝ^{rn},
  h_{l+1} = h_l + L^{−α} (rn)^{−1/2} W_2^{(l)} φ(a_l),  α ∈ [½, 1],

W_1^{(l)} ∈ ℝ^{rn×n}, W_2^{(l)} ∈ ℝ^{n×rn}, φ with φ, φ′ pseudo-Lipschitz (or C² with bounded φ″; say which you need).
Backward (all B forward passes first, then the backward, so the ordering hypothesis holds per matrix):
δ_L = ψ(h_L, v) coordinatewise, ψ pseudo-Lipschitz (linear readout ψ = v, or ψ = h_L);

  e_l = (rn)^{−1/2} W_2^{(l)ᵀ} δ_{l+1}  (transposed use, ρ = 1/r),  b_l = φ′(a_l) ⊙ e_l,
  d_l = n^{−1/2} W_1^{(l)ᵀ} b_l  (transposed use, ρ = r),
  δ_l = δ_{l+1} + L^{−α} (d_l − (⟨d_l, u_l⟩/n) u_l) / √(ε + ‖h_l‖²/n).

Two weight laws: **(U) untied**, all W^{(l)} independent; **(T) depth-tied**, W_i^{(l)} = W_i for every l (each matrix
then has LB forward uses before its LB transposed uses). For each fixed (L, B) this is a finite program of the class
above, so the given results hold block by block as n → ∞. The question is uniformity in L.

For a transposed use k write the executed ratio R_k = (‖g^k‖²/n_{out(k)}) / (‖x̃^k‖²/n_{in(k)}) and the executed radial
share s_l = cos²(d_l, u_l).

## Questions

1. **Limit, uniformly in L.** (a) For (U) with α ∈ [½, 1] and (T) with α = 1, show that the limit energies of the
   transposed inputs, E δ_l², E b_l², and of the stream are bounded above and below by constants independent of L and l
   (the lower bound needs a nondegeneracy hypothesis on ψ, φ′; state it). (b) For (T) with α ∈ [½, 1), determine the
   growth in L of the stream and of these energies (we expect the tied block outputs to add coherently, size
   L^{1−α}), and say whether the sandwich ratio E Z_k²/E X_k² still lies in [ρ, ρ(1 + ρ)] with Q bounded away from 0
   after the natural renormalisation; if it degenerates, give the sharp form.

2. **Finite width, uniformly in L (the main question).** Find the smallest exponent p you can, and prove: for every
   ε′, δ > 0 there is C independent of n and L such that n ≥ C L^p implies, with probability at least 1 − δ,
   simultaneously for every block l and both transposed uses k in it,

     ρ_k (1 − ε′) ≤ R_k ≤ ρ_k (1 + ρ_k)(1 + ε′),  s_l ≤ r/(1 + r) + ε′,

   together with the two-sided energy bounds of 1(a) for ‖x̃^k‖²/n_{in(k)}. Do this separately for (U) α ∈ [½, 1),
   (U) α = 1, (T) α = 1, and (T) α ∈ [½, 1) in whatever normalisation 1(b) makes meaningful. State p explicitly for
   each case (log factors allowed), and say whether it is necessary: give a program of this class where n ≍ L^{p′},
   p′ < p, violates a bound with probability bounded away from 0, or say the exponent is not known to be sharp.
   Note the obstruction we see: propagating the master theorem's O(n^{−1/2}) errors through L blocks with the
   worst-case Lipschitz constant Π_l (1 + C L^{−α}) = e^{C L^{1−α}} is exponential for α < 1, so a polynomial p must use
   the randomness (independence across blocks in (U); something else in (T)), or a finite-width argument that bypasses
   the limit (e.g. exact conditioning on the forward outputs, W = Y X⁺ + W̃ Π_X^⊥ with W̃ independent, which splits
   g^k into an orthogonal Gaussian part and a part in the span of the forward inputs). If the bounds cannot hold
   uniformly for some case (we suspect (T) with α = ½ is the hardest), give the counterexample and the sharp
   replacement (a smaller depth range, a different constant, or a growing correction).
   Corollary to state: along any sequence (n, L) → ∞ with n/L^p → ∞, max_k dist(R_k, [ρ_k, ρ_k(1 + ρ_k)]) → 0 and
   max_l (s_l − r/(1 + r))_+ → 0 in probability.

3. **Growing B.** Now let B = B(n) → ∞ (each matrix has B forward uses in (U), LB in (T)). (a) Under what joint
   condition on B, L, n (e.g. B L^{p_B} ≪ n) do the conclusions of 2 hold, per stream b and averaged over b? (b) If
   (number of forward uses of w)/n_{I(w)} → β_w > 0 (the forward inputs span a fixed fraction of w's input space), find
   the sharp limiting constants of R_k and s_l as functions of β_w and ρ_w: we expect the Gaussian part to lose the
   fraction carried by that span, a lower constant like ρ_w(1 − β_w)_+, vanishing once the forward inputs span the input
   space (Wᵀδ is then determined by the forward outputs), and an upper constant of operator-norm type (1 + √ρ)²-like.
   Confirm or refute, with the exact law of the forward inputs you need (e.g. iid streams, Σ_0 = I).

## What it discharges

- **Engine assumptions** (`tensor_engine/assumptions.py`): `RANDOM_BACKWARD_INDEPENDENCE` (W0ᵀg read at its CLT size,
  the Ż term neither cancelling it nor exceeding it by more than a constant) and the norm's `bounded radial share`
  (`primitives/norm.py`), at init. The engine derives coefficients along depth rays (residual multiplier L^{−α}), so
  P39's fixed-program theorem covers each depth but not the joint (n, L) limit; question 2 supplies it, with the
  width–depth condition n ≥ C L^p stated where the engine reads it. Question 3 decides whether a growing batch or
  context needs its own condition.
- **Shipped claims tied:** `transpose_sandwich`, `radial_share_bound` (`tensor_engine/claims/transpose_bounds.py`,
  Lean cores in `Proofs/TransposeBounds/Core.lean`), `linear_backward_random` (the backward linear rule) and
  `rms_norm_backward` (its radial-share lower factor).
