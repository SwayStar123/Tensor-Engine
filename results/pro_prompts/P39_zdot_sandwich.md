# The Ż sandwich: a transposed use of a Gaussian matrix after all its forward uses is within [1, 1 + ρ] of its CLT size

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need. Conventions: 0⁻¹ = 0 and x/0 = 0 throughout
(this is how the formal development reads degenerate quotients); "pseudo-Lipschitz" means |f(x) − f(y)| ≤
L|x − y|(1 + |x|^p + |y|^p) for some L, p.

## Setting

**Spaces and matrices.** Fix A ≥ 1 spaces with integer ratios r_1, …, r_A ≥ 1; at scale m the space a is ℝ^{n_a},
n_a = r_a m, and m → ∞. Fix M matrices; matrix w has an output space O(w) and an input space I(w) and is
W_w ∈ ℝ^{n_{O(w)} × n_{I(w)}}, all entries of all matrices iid N(0, 1). Write ρ_w = r_{O(w)} / r_{I(w)}.

**Program (NETSOR⊤).** Instructions k = 0, 1, …, K − 1. Instruction k uses matrix w(k), forward (tr k = false) or
transposed (tr k = true). Its input space is in(k) = I(w) if forward, O(w) if transposed; its output space out(k) is
the other one. Its input is the vector x̃^k ∈ ℝ^{n_{in(k)}} with coordinates

  x̃^k_j = σ_k φ_k((g^u_j)_{u < k, out(u) = in(k)}),

σ_k ∈ ℝ, φ_k pseudo-Lipschitz (a constant φ_k gives an initial vector), and its output is

  g^k = n_{I(w)}^{−1/2} W_w x̃^k (forward),  g^k = n_{I(w)}^{−1/2} W_wᵀ x̃^k (transposed).

So the same matrix may be used any number of times in each orientation, on inputs that depend on its own earlier
outputs (a batch through a forward and a backward pass, weight tying, a training step). Uses of one matrix split into
two **classes** (forward, transposed); for a use k the **opposite class** is the other orientation of the same matrix.
Define the use ratio ρ(k) = n_{in(k)} / n_{I(w(k))}: 1 for a forward use, ρ_w for a transposed use.

**Limit row map (the repository's normal form).** For each space a let ξ^{(a)} = (ξ_k)_{out(k) = a} be a standard
Gaussian vector, independent across spaces; E below is over these. Recursively in k define random variables Z_k (a
function of ξ^{(out(k))}), and, for each use k, its limit Gram–Schmidt quantities in its input space:

- Gram matrix within a class: Γ_{ku} = E[x̃^k x̃^u] for k, u in the same class, x̃^k = σ_k φ_k((Z_u)_{u<k, out(u)=in(k)});
- L* the Cholesky factor of Γ computed with 0⁻¹ = 0 (a zero pivot L*_ss = 0 makes every later L*_ks = 0);
- λ_k = 1/L*_kk; res_k = x̃^k − Σ_{u<k, same class} L*_ku dir_u; dir_k = λ_k res_k (so the dir of a class are
  orthonormal or 0 in L²);
- Ż coefficients c*_tk = E[ξ_t res_k] for every earlier use t < k of the opposite class (ξ_t lives in out(t) = in(k));
- γ_s = λ_s (L*_ss ξ_s + √ρ(s) Σ_{t<s, opposite to s} c*_ts dir_t);
- **Z_k = √ρ(k) (Σ_{s<k, same class} L*_ks γ_s + L*_kk ξ_k) + ρ(k) Σ_{t<k, opposite class} c*_tk dir_t.**

Split Z_k = Ẑ_k + Ż_k, where Ẑ_k = √ρ(k) Σ_{s≤k, same class} L*_ks ξ_s (the Gaussian part) and Ż_k is the rest.

## Given results (you may use them)

- **Square master theorem (proved in Lean, `netsor_general_master_theorem`).** For A = 1, r_1 = 1 (square matrices,
  factor n^{−1/2}) and every pseudo-Lipschitz ψ: (1/n) Σ_i ψ(g^0_i, …, g^{K−1}_i) → E ψ(Z_0, …, Z_{K−1}) in probability,
  with Z given by exactly the row map above (ρ ≡ 1). No nondegeneracy is assumed: zero pivots are allowed.
- **Covariance form (Lean `zdotStar_eq_cov`, any number of uses):** c*_tk = E[ξ_t res_k]; with differentiable φ also
  c*_tk = E[∂ res_k / ∂ξ_t] (total derivative, `zdotGM_stein`). Z is not jointly Gaussian when some c*_tk ≠ 0.
- **Single-use special case (Lean, `netsor_transpose_master_theorem`).** If every matrix is used at most once forward and
  at most once transposed, forward first, then for the transposed use t of the matrix used forward at s:
  Z_t = b*_t x̃^s + a*_t ξ_t with a*_t² = E(x̃^t)², b*_t = E[Z_s x̃^t]/E[(x̃^s)²]; if every b* = 0 the limit is the
  gradient-independence (GIA) prediction.
- **Innovation bound (Lean, `propagation_zdot`, block embedding).** In the repository's rectangular embedding
  (`Blocks.Spec`: matrix w is (m dO_w) × (m dI_w), factor 1/√(m dI_w)) the Ż term of the Gram–Schmidt **innovation**
  of a use k has mean square over the output at most (inD/dI)(inD/outD) times the mean square of the innovation's
  projection on the opposite uses' Gaussians, which is at most the innovation's mean square (Bessel). This bounds only
  the innovation's Ż, not the whole Ż_k (earlier same-class uses carry their own Ż through γ_s), and says nothing about
  a lower bound.

## Questions

0. **Normal forms.** (a) Confirm the rectangular limit row map above: either derive the master theorem for the
   multi-space program from the square one (e.g. by the block embedding, or by re-running exact resampling with the
   factor n_{I(w)}^{−1/2}), or correct the transcription (in particular the √ρ and ρ factors) and use your corrected
   form in what follows. (b) Show that for every use k, Ż_k = Σ_{t<k, opposite class} β_tk x̃^t for coefficients β
   computed from L* and c* (Yang's form "Ż = Σ c_s x̃^s"), and give β. (c) Show the total coefficient identity, for
   every use k of every program (we believe no ordering is needed, since ξ_t is independent of every dir_s with s < t;
   check this, including zero pivots):

   Ż_k = ρ(k) Σ_{t<k, opposite class} E[ξ_t x̃^k] dir_t,

   i.e. the Ż contributions carried by the earlier same-class γ_s and by the innovation add up to the projection of
   the whole input x̃^k on the opposite uses' Gaussians.

1. **Sandwich.** Assume the ordering hypothesis: for every matrix, every forward use precedes every transposed use
   (per matrix; uses of other matrices may interleave arbitrarily). Prove that for every transposed use k of matrix w:

   (i) Ẑ_k is independent of (dir_t)_{t forward use of w}, and E[Ẑ_k Ż_k] = 0;
   (ii) ρ_w E(x̃^k)² ≤ E Z_k² ≤ ρ_w (1 + ρ_w) E(x̃^k)²;
   (iii) the lower bound is an equality iff x̃^k is L²-orthogonal to every ξ_t (t a forward use of w), and the upper
   bound iff x̃^k lies in their span; both are attained by programs of this class (give witnesses: e.g. a backward pass
   seeded by a fresh readout vector, and the loss ½‖g^s‖² on a forward output).

   (The case ρ_w ≤ 1, fan_out ≤ fan_in, gives the factor 2 the engine targets; we expect 1 + ρ_w in general. Refute
   if the dependence on ρ_w is different.) State the finite-width corollary that the master theorem gives:
   ‖g^k‖²/n_{out(k)} lies in [ρ_w, ρ_w(1 + ρ_w)]·‖x̃^k‖²/n_{in(k)} + o_P(1).

2. **Necessity of the ordering.** Without the ordering hypothesis (e.g. one SGD step: W forward, Wᵀ, W forward again on
   an input depending on the backward output), does either side of (ii) survive for every use (with ρ(k) in place of
   ρ_w)? Give the sharp constants or a counterexample program with E Z_k² < ρ(k) E(x̃^k)² (cancellation) and the best
   upper constant you can prove (we expect at most (1 + √ρ)²-type bounds from the cross term).

3. **Corollary: radial share of a normalisation's output gradient.** Let y = x̃^{t_1} be a vector in space a used as the
   forward input of uses t_1, …, t_J (matrices w_1, …, w_J, repetitions allowed) and as the argument of no other φ (a
   normalisation output that feeds only linear maps at init). Let a loss gradient flow back through these uses only,
   i.e. the gradient at y is g = Σ_w n_{I(w)}^{−1/2} W_wᵀ δ_w, where δ_w ∈ ℝ^{n_{O(w)}} is the sum of the backward
   inputs at the outputs of the uses of w on y, each δ_w a later instruction's input in the program (ordering hypothesis
   in force). In the limit, with Y = the row of y and G = Σ_w Z_{k_w} (k_w the transposed use with input δ_w), define
   the radial share s = E[G Y]² / (E G² · E Y²). Prove s ≤ R/(1 + R), R = Σ_{distinct w} ρ_w, so s ≤ 1/2 for one
   square consumer, and that the bound is sharp. Then show the executed per-vector radial share cos²(g, y) =
   ⟨g, y⟩² / (‖g‖² ‖y‖²) converges in probability to s when E G² E Y² > 0.

4. **Moments (optional).** Extend 1 and 3 to NETSOR⊤+ programs (each φ_k may also take finitely many earlier scalar
   moments μ_b = (1/n_a) Σ_i ψ_b(rows of space a) as arguments; the limit row map is the same with the moments frozen at
   their limits). This is needed for an RMS normalisation, which divides by such a moment.

## What it discharges

- **Engine assumptions** (`tensor_engine/assumptions.py`): `RANDOM_BACKWARD_INDEPENDENCE` ("random backward
  independence": W0ᵀg read at its CLT size, the Ż term neither exceeding nor cancelling it; today proved only for one
  forward and one transposed use per matrix), `bounded radial share` (stated by `primitives/norm.py`, the norm's
  backward rule), and the init readings of `COEFFICIENT_GRADIENT_INDEPENDENCE`, `CONTRACT_GRADIENT_INDEPENDENCE`
  ("gradient independence") and `VALUES_GRADIENT_INDEPENDENCE` (their training readings stay as they are).
- **Shipped rule / claim tied:** `linear_backward_random` (the CLT backward reading, `rules.backward` for linear) and
  `rms_norm_backward` / `l2_norm_backward` (mean(dx²) = (1 − cos² r(2 − r)) mean(u²)/(ms + eps): the radial share bound
  makes the norm's gradient exponent two-sided). Builds on `netsor_general_master_theorem`, `zdotStar_eq_cov`,
  `propagation_zdot`.
- **Reach** (models of the 185 measured that state it): random backward independence 185, bounded radial share 150,
  coefficient-gradient independence 52, gradient independence 25, values-gradient independence 25.
