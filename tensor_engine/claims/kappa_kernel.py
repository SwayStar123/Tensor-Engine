"""The exact first-step gain a and curvature b at init (`tp.kernel`, `tp.kappa`), pro answers P77b, P79 and P80: the
batch contractions of a and b over iid step and held-out batches, the Gaussian particle Gram's fourth moment (the
1 + K/V factor), the cross-entropy Hessian's bounds, and the readout sign-atom criterion.

Lean: statements generated into `formal/TensorEngine/Generated/KappaKernel.lean`; proofs in
`formal/TensorEngine/Proofs/KappaKernel.lean` (lemmas under `formal/TensorEngine/Proofs/KappaKernel/`)."""
from __future__ import annotations

from .core import PROBABILITY, Claim, claim_exports

AREA = "KappaKernel"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Real",
                                 "Mathlib.Analysis.Matrix.MeasurableSpace")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS: tuple[str, ...] = ()

# the uniform prediction u = 1/K, the residual u - e_y at zero logits and H0 = diag u - u u^T (P77b §2.1, §3.3)
_UNIFORM = """
  let u : Fin K → ℝ := fun _ => (K : ℝ)⁻¹
  let r0 : Fin K → Fin K → ℝ := fun y => u - Pi.single y 1
  let H0 : Matrix (Fin K) (Fin K) ℝ := Matrix.diagonal u - Matrix.vecMulVec u u"""

KERNEL_BATCH_CONTRACTIONS = Claim(
    name="kernel_batch_contractions",
    used_by=("tp.kernel.first_order_gains (for a group whose transform's kernel gain is `tp.limits._bilinear`: SGD, or "
             "Adam with eps above the gradient's order; Adam's psi(G) gains `_closed` / `_sign` are not V = (1/B) sum U. "
             "The expectation, over its replicas' iid step and held-out batches (B' = B there), of each replica's exact "
             "a = sum over held-out x step rows of w_H w_S r_H^T K r_S and of `tp.kernel._curvature`'s b = w_H sum "
             "fdot^T H fdot, w = 1 / (B T) per batch; P77b (22), (23), (25))"),
    statement=("Over a finite example law mu (sequences of T positions, K classes), a step batch of B >= 1 and an "
               "independent held-out batch of B' >= 1 iid examples, a deterministic matrix kernel K(w, t; w', s) (the "
               "limit's lr J J^T), any residual r(w', s) and any curvature H(w, t): with U(w, t; w') = (1/T) sum_s "
               "K(w, t; w', s) r(w', s), the tangent V = (1/B) sum_b U(w, t; z_b), the mean tangent tau(w, t) = "
               "E_w' U(w, t; w'), a = (1 / B' T) sum_(e, t) r^T V and b = (1 / B' T) sum_(e, t) V^T H V: (1) E a = "
               "E_w (1/T) sum_t r^T tau and E b = E_w (1/T) sum_t [(1/B) E_w' U^T H U + ((B - 1)/B) tau^T H tau] "
               "(the within-sequence position cross terms stay in U, so B -> B T is not exact). (2) P77b (22), (23), "
               "one held-out example: one row per example (x, y), y | x ~ pi(x), a scalar kernel k(x, x'), the uniform logits' residual "
               "r0(y) = u - e_y and H0 = diag u - u u^T: A = E k(X, X') e(X)^T e(X') with e = u - pi, B_* = (1/K)[(c_K "
               "/ B) E k(X, X')^2 + ((B - 1)/B) E |t(X)|^2], c_K = 1 - 1/K, t(x) = E_x' k(x, x') e(x'), and E |t|^2 = "
               "E k(X, X') k(X, X'') e(X')^T e(X''). (3) P77b (25): sequences with targets Y(w, s), a scalar kernel "
               "k(w, t; w', s), the held position uniform: A = E r0(Y_t)^T t_t and B_* = (1/K)[(1/B) E |U_t|^2 + "
               "((B - 1)/B) E |t_t|^2]. Finite example spaces: the engine's id-encoded token sequences, not its dense "
               "Gaussian inputs."),
    terms=(),
    lean_identity="""
(∀ {Ω : Type} [Fintype Ω] (μ : Ω → ℝ) (B B' T K : ℕ) (r : Ω → Fin T → Fin K → ℝ)
    (𝒦 : Ω → Fin T → Ω → Fin T → Matrix (Fin K) (Fin K) ℝ) (H : Ω → Fin T → Matrix (Fin K) (Fin K) ℝ),
  (∀ ω, 0 ≤ μ ω) → ∑ ω, μ ω = 1 → 0 < B → 0 < B' →
  let E : (n : ℕ) → ((Fin n → Ω) → ℝ) → ℝ := fun n F => ∑ z : Fin n → Ω, (∏ i, μ (z i)) * F z
  let U : Ω → Fin T → Ω → Fin K → ℝ := fun ω t ω' => (T : ℝ)⁻¹ • ∑ s, Matrix.mulVec (𝒦 ω t ω' s) (r ω' s)
  let V : Ω → Fin T → (Fin B → Ω) → Fin K → ℝ := fun ω t z => (B : ℝ)⁻¹ • ∑ b, U ω t (z b)
  let τ : Ω → Fin T → Fin K → ℝ := fun ω t => ∑ ω', μ ω' • U ω t ω'
  E B' (fun y => E B (fun z => ((B' : ℝ) * T)⁻¹ * ∑ e, ∑ t, r (y e) t ⬝ᵥ V (y e) t z))
      = ∑ ω, μ ω * ((T : ℝ)⁻¹ * ∑ t, r ω t ⬝ᵥ τ ω t) ∧
    E B' (fun y => E B (fun z =>
        ((B' : ℝ) * T)⁻¹ * ∑ e, ∑ t, V (y e) t z ⬝ᵥ Matrix.mulVec (H (y e) t) (V (y e) t z)))
      = ∑ ω, μ ω * ((T : ℝ)⁻¹ * ∑ t, ((B : ℝ)⁻¹ * ∑ ω', μ ω' * (U ω t ω' ⬝ᵥ Matrix.mulVec (H ω t) (U ω t ω'))
          + ((B : ℝ) - 1) / B * (τ ω t ⬝ᵥ Matrix.mulVec (H ω t) (τ ω t))))) ∧
(∀ {X : Type} [Fintype X] (K B : ℕ) (ρ : X → ℝ) (π : X → Fin K → ℝ) (k : X → X → ℝ),
  (∀ x, 0 ≤ ρ x) → ∑ x, ρ x = 1 → (∀ x y, 0 ≤ π x y) → (∀ x, ∑ y, π x y = 1) → 0 < B →""" + _UNIFORM + """
  let E : ((Fin B → X × Fin K) → ℝ) → ℝ := fun F => ∑ z : Fin B → X × Fin K, (∏ i, ρ (z i).1 * π (z i).1 (z i).2) * F z
  let V : X → (Fin B → X × Fin K) → Fin K → ℝ := fun x z => (B : ℝ)⁻¹ • ∑ b, k x (z b).1 • r0 (z b).2
  let e : X → Fin K → ℝ := fun x => u - π x
  let t : X → Fin K → ℝ := fun x => ∑ x', ρ x' • k x x' • e x'
  ∑ x, ∑ y, ρ x * π x y * E (fun z => r0 y ⬝ᵥ V x z) = ∑ x, ∑ x', ρ x * ρ x' * k x x' * (e x ⬝ᵥ e x') ∧
    ∑ x, ∑ y, ρ x * π x y * E (fun z => V x z ⬝ᵥ Matrix.mulVec H0 (V x z))
      = (K : ℝ)⁻¹ * ((1 - (K : ℝ)⁻¹) / B * ∑ x, ∑ x', ρ x * ρ x' * k x x' ^ 2
          + ((B : ℝ) - 1) / B * ∑ x, ρ x * (t x ⬝ᵥ t x)) ∧
    ∑ x, ρ x * (t x ⬝ᵥ t x) = ∑ x, ∑ x', ∑ x'', ρ x * ρ x' * ρ x'' * (k x x' * k x x'' * (e x' ⬝ᵥ e x''))) ∧
(∀ {Ω : Type} [Fintype Ω] (K B T : ℕ) (μ : Ω → ℝ) (Y : Ω → Fin T → Fin K) (k : Ω → Fin T → Ω → Fin T → ℝ),
  (∀ ω, 0 ≤ μ ω) → ∑ ω, μ ω = 1 → 0 < B → 0 < K →""" + _UNIFORM + """
  let E : ((Fin B → Ω) → ℝ) → ℝ := fun F => ∑ z : Fin B → Ω, (∏ i, μ (z i)) * F z
  let Ut : Ω → Fin T → Ω → Fin K → ℝ := fun ω t ω' => (T : ℝ)⁻¹ • ∑ s, k ω t ω' s • r0 (Y ω' s)
  let tt : Ω → Fin T → Fin K → ℝ := fun ω t => ∑ ω', μ ω' • Ut ω t ω'
  let V : Ω → Fin T → (Fin B → Ω) → Fin K → ℝ := fun ω t z => (B : ℝ)⁻¹ • ∑ b, Ut ω t (z b)
  ∑ ω, μ ω * ((T : ℝ)⁻¹ * ∑ t, E (fun z => r0 (Y ω t) ⬝ᵥ V ω t z))
      = ∑ ω, μ ω * ((T : ℝ)⁻¹ * ∑ t, r0 (Y ω t) ⬝ᵥ tt ω t) ∧
    ∑ ω, μ ω * ((T : ℝ)⁻¹ * ∑ t, E (fun z => V ω t z ⬝ᵥ Matrix.mulVec H0 (V ω t z)))
      = (K : ℝ)⁻¹ * ((B : ℝ)⁻¹ * ∑ ω, μ ω * ((T : ℝ)⁻¹ * ∑ t, ∑ ω', μ ω' * (Ut ω t ω' ⬝ᵥ Ut ω t ω'))
          + ((B : ℝ) - 1) / B * ∑ ω, μ ω * ((T : ℝ)⁻¹ * ∑ t, tt ω t ⬝ᵥ tt ω t)))
""",
)

GRAM_GJG_MOMENT = Claim(
    name="gram_gjg_moment",
    used_by=("assumptions.KAPPA_PARTICLE_BIAS (a readout second moment formed as a V-particle Gram average carries "
             "exactly the relative factor 1 + K/V in E b: the K-linear part of its 1/V coefficient; P77b (37), (38), "
             "(39), (40); its polarised form covers E b's cross terms at B >= 2)"),
    statement=("G = (1/m) sum_a v_a v_a^T for m >= 1 independent columns v_a, each of K independent N(0, 1) "
               "coordinates (the Gram's fourth moment by Isserlis, proved here, not assumed): E G = I; E G_ij G_kl = "
               "d_ij d_kl + (1/m)(d_ik d_jl + d_il d_jk); for every symmetric J, E[G J G] = (1 + 1/m) J + (tr J / m) I; "
               "and at the uniform logits (r0 = u - e_y, H0 = diag u - u u^T, K >= 1) E r0^T G r0 = 1 - 1/K, "
               "E r0^T G H0 G r0 = ((K - 1)/K^2)(1 + K/m), and for all r orthogonal to 1 and any r', E r'^T G H0 G r = "
               "(1 + K/m) r'^T H0 r. The factor 1 + K/m is exact only at the uniform logits (H = H0) with "
               "identity-covariance Gaussian particles."),
    terms=(),
    lean_identity="(" + PROBABILITY + """ (K m : ℕ) (v : Fin m → Fin K → Ω → ℝ),
  0 < m → (∀ a, iIndepFun (v a)) → (∀ a i, HasLaw (v a i) (gaussianReal 0 1)) →
  iIndepFun (fun a ω i => v a i ω) →
  let G : Ω → Matrix (Fin K) (Fin K) ℝ :=
    fun ω => (m : ℝ)⁻¹ • ∑ a, Matrix.vecMulVec (fun i => v a i ω) (fun i => v a i ω)
  (∀ i j, ∫ ω, G ω i j = if i = j then 1 else 0) ∧
  (∀ i j k l, ∫ ω, G ω i j * G ω k l = (if i = j ∧ k = l then 1 else 0)
      + (m : ℝ)⁻¹ * ((if i = k ∧ j = l then 1 else 0) + (if i = l ∧ j = k then 1 else 0))) ∧
  (∀ J : Matrix (Fin K) (Fin K) ℝ, J.IsSymm → ∀ i j,
      ∫ ω, (G ω * J * G ω) i j = (1 + (m : ℝ)⁻¹) * J i j + (m : ℝ)⁻¹ * J.trace * (if i = j then 1 else 0)) ∧
  (0 < K →""" + _UNIFORM.replace("\n  ", "\n    ") + """
    (∀ y : Fin K, ∫ ω, r0 y ⬝ᵥ Matrix.mulVec (G ω) (r0 y) = 1 - (K : ℝ)⁻¹ ∧
      ∫ ω, r0 y ⬝ᵥ Matrix.mulVec (G ω * H0 * G ω) (r0 y) = ((K : ℝ) - 1) / (K : ℝ) ^ 2 * (1 + (K : ℝ) / m)) ∧
    ∀ r r' : Fin K → ℝ, ∑ i, r i = 0 →
      ∫ ω, r' ⬝ᵥ Matrix.mulVec (G ω * H0 * G ω) r = (1 + (K : ℝ) / m) * (r' ⬝ᵥ Matrix.mulVec H0 r)))
""",
)

SOFTMAX_HESSIAN_LIPSCHITZ = Claim(
    name="softmax_hessian_lipschitz",
    used_by=("tp.kernel._curvature (bounds the error of the H0 forms: replacing its Hessian H(p) = diag p - p p^T by "
             "H0 at the uniform logits moves fdot^T H fdot by at most 3 |p - u| |fdot|^2; P77b (8)-(10), "
             "P79 (1.9)-(1.11))"),
    statement=("Softmax p(f) on K classes, H(f) = diag p - p p^T (Euclidean norms, in squared form): 0 <= v^T H v <= "
               "|v|^2 / 2 and |H v| <= |v| / 2 (||H||_op <= 1/2); |p(f) - p(g)| <= |f - g| / 2; |(H(f) - H(g)) v| <= "
               "3 |p(f) - p(g)| |v| <= (3/2) |f - g| |v|. At zero logits H(0) = H0 = diag u - u u^T, |H0 v| <= |v| / K "
               "with equality on a nonzero v, so ||H0||_op = 1/K for K >= 2 (H0 = 0 at K = 1)."),
    terms=(),
    lean_identity="""
(∀ {K : ℕ} (f g v : Fin K → ℝ),
  let p : (Fin K → ℝ) → Fin K → ℝ := fun z i => Real.exp (z i) / ∑ j, Real.exp (z j)
  let H : (Fin K → ℝ) → Matrix (Fin K) (Fin K) ℝ := fun z => Matrix.diagonal (p z) - Matrix.vecMulVec (p z) (p z)
  0 ≤ v ⬝ᵥ Matrix.mulVec (H f) v ∧ v ⬝ᵥ Matrix.mulVec (H f) v ≤ 1 / 2 * (v ⬝ᵥ v) ∧
    Matrix.mulVec (H f) v ⬝ᵥ Matrix.mulVec (H f) v ≤ 1 / 4 * (v ⬝ᵥ v) ∧
    (p f - p g) ⬝ᵥ (p f - p g) ≤ 1 / 4 * ((f - g) ⬝ᵥ (f - g)) ∧
    Matrix.mulVec (H f - H g) v ⬝ᵥ Matrix.mulVec (H f - H g) v ≤ 9 * ((p f - p g) ⬝ᵥ (p f - p g)) * (v ⬝ᵥ v) ∧
    Matrix.mulVec (H f - H g) v ⬝ᵥ Matrix.mulVec (H f - H g) v ≤ 9 / 4 * ((f - g) ⬝ᵥ (f - g)) * (v ⬝ᵥ v)) ∧
(∀ {K : ℕ}, 0 < K →
  let u : Fin K → ℝ := fun _ => (K : ℝ)⁻¹
  let H0 : Matrix (Fin K) (Fin K) ℝ := Matrix.diagonal u - Matrix.vecMulVec u u
  (fun i => Real.exp ((0 : Fin K → ℝ) i) / ∑ j, Real.exp ((0 : Fin K → ℝ) j)) = u ∧
    (∀ v : Fin K → ℝ, Matrix.mulVec H0 v ⬝ᵥ Matrix.mulVec H0 v ≤ ((K : ℝ) ^ 2)⁻¹ * (v ⬝ᵥ v)) ∧
    (2 ≤ K → ∃ v : Fin K → ℝ, v ≠ 0 ∧ Matrix.mulVec H0 v ⬝ᵥ Matrix.mulVec H0 v = ((K : ℝ) ^ 2)⁻¹ * (v ⬝ᵥ v)))
""",
)

PSD_NULL_IFF = Claim(
    name="psd_null_iff",
    used_by=("tp.program.LimitModel._sign_check (only its almost-sure half: it never forms C, it flags a leading "
             "coordinate that is zero on every sampled particle, a probability-one atom, and r^T V = 0 almost surely iff "
             "C r = 0, C = E V V^T, is that event's criterion; the analytic dichotomy, P80 (3.5), no atom otherwise, is "
             "not formalised; P80 Theorem 3.3)"),
    statement=("For a positive semidefinite C, r^T C r = 0 iff C r = 0. For square-integrable features V_1..V_N (any "
               "law) and their uncentred second moment C = E V V^T: C is positive semidefinite, E (r^T V)^2 = r^T C r, "
               "and r^T V = 0 almost surely iff C r = 0 (P80 (3.4) with probability one; the analytic dichotomy "
               "(3.5), no atom otherwise, is not formalised)."),
    terms=(),
    lean_identity="""
(∀ {N : ℕ} (C : Matrix (Fin N) (Fin N) ℝ) (r : Fin N → ℝ), C.PosSemidef →
  (r ⬝ᵥ Matrix.mulVec C r = 0 ↔ Matrix.mulVec C r = 0)) ∧
(""" + PROBABILITY + """ {N : ℕ} (V : Fin N → Ω → ℝ),
  (∀ i, MemLp (V i) 2) →
  let C : Matrix (Fin N) (Fin N) ℝ := Matrix.of fun i j => ∫ ω, V i ω * V j ω
  C.PosSemidef ∧ (∀ r : Fin N → ℝ, ∫ ω, (∑ i, r i * V i ω) ^ 2 = r ⬝ᵥ Matrix.mulVec C r) ∧
    ∀ r : Fin N → ℝ, ((∀ᵐ ω, ∑ i, r i * V i ω = 0) ↔ Matrix.mulVec C r = 0))
""",
)

BALANCED_SIGNATURE_GRADIENT_ZERO = Claim(
    name="balanced_signature_gradient_zero",
    used_by=("tp.program.LimitModel.step (a readout's first step on rows whose signatures' residuals cancel is "
             "exactly zero in the limit: the atom `tp.reference.limit_data` avoids by skewing its labels; P80 "
             "Corollary 3.4)"),
    statement=("Rows i with feature signature sig(i) (V_i = Psi_sig(i)): (1) if every signature's residuals sum to "
               "zero, sum_i c_i Psi_sig(i) = 0 for every feature vector Psi; (2) for the uniform logits' residual "
               "c_i = 1/K - [y_i = k] that is n_(s,k) K = n_s for every signature s; (3) with square-integrable Psi "
               "whose second moment E Psi Psi^T is positive definite, the class-k readout gradient sum_i c_i "
               "Psi_sig(i) is zero almost surely iff n_(s,k) K = n_s for every s (P80 (3.7), its probability-one side). PD "
               "is needed only on the active signatures: take S to index them."),
    terms=(),
    lean_identity="""
(∀ {N S D : ℕ} (sig : Fin N → Fin S) (c : Fin N → ℝ) (Ψ : Fin S → Fin D → ℝ),
  (∀ s, ∑ i ∈ Finset.univ.filter (fun i => sig i = s), c i = 0) → ∑ i, c i • Ψ (sig i) = 0) ∧
(∀ {N S K : ℕ} (sig : Fin N → Fin S) (y : Fin N → Fin K) (k : Fin K),
  ((∀ s, ∑ i ∈ Finset.univ.filter (fun i => sig i = s), ((K : ℝ)⁻¹ - if y i = k then 1 else 0) = 0) ↔
    ∀ s, ((Finset.univ.filter (fun i => sig i = s ∧ y i = k)).card : ℝ) * K
      = (Finset.univ.filter (fun i => sig i = s)).card)) ∧
(""" + PROBABILITY + """ {N S K : ℕ} (sig : Fin N → Fin S) (y : Fin N → Fin K) (k : Fin K)
    (Ψ : Fin S → Ω → ℝ),
  (∀ s, MemLp (Ψ s) 2) → (Matrix.of fun s s' => ∫ ω, Ψ s ω * Ψ s' ω).PosDef →
  ((∀ᵐ ω, ∑ i, ((K : ℝ)⁻¹ - if y i = k then 1 else 0) * Ψ (sig i) ω = 0) ↔
    ∀ s, ((Finset.univ.filter (fun i => sig i = s ∧ y i = k)).card : ℝ) * K
      = (Finset.univ.filter (fun i => sig i = s)).card))
""",
)

PARITY_T_EVEN_W_ODD = Claim(
    name="parity_t_even_w_odd",
    used_by=("assumptions.BP_LIKE_READOUT (the network-curvature part E[r'^T W] of b vanishes at r^0: W is odd in the "
             "readout R, so a law of (R, hidden jets, residuals) invariant under R -> -R averages it to zero; P114 §7.1, "
             "(7.1)-(7.2))"),
    statement=("Readout R (K x n), hidden second jets Q_i (P x P), any other randomness xi (hidden first jets, step "
               "residuals, inputs). (1) For any step direction d(R, xi) odd in R, the second jet W = R (d^T Q_i d)_i is "
               "odd in R; if (R, xi, Q, r') and (-R, xi, Q, r') have the same law (r' any contraction vector, e.g. a "
               "random held-out residual) and (R, xi) -> d is measurable, E[r'^T W] = 0. The Bochner integral is 0 for "
               "a non-integrable integrand, so the identity needs no integrability; it is the expectation wherever "
               "that exists. (2) The step P114's W^0 takes is such a d: the batch gradient d = eta psi(sum_b "
               "(R L_b)^T r_b) of the frozen step residuals r_b with odd psi (SGD: identity; sign) is odd in R, the "
               "tangent T = -R L' d of any held-out first jet L' is even (P114 §7.1: the prompt's 'T flips with R' is "
               "reversed), and d is measurable for measurable psi. (3) For SGD's kernel R A R^T (even) and f = R h "
               "(odd), (R, A, h) ~ (-R, A, h) gives E[R A R^T H f] = 0 for any fixed H (P114 (7.2)). Parity alone "
               "gives no integer-power width expansion (P114 §7.1)."),
    terms=(),
    lean_identity="""
(∀ {K n P : ℕ} {Ξ : Type*} [MeasurableSpace Ξ] (d : Matrix (Fin K) (Fin n) ℝ → Ξ → Fin P → ℝ),
  (∀ R ξ, d (-R) ξ = -d R ξ) →
  let W : Matrix (Fin K) (Fin n) ℝ → Ξ → (Fin n → Matrix (Fin P) (Fin P) ℝ) → Fin K → ℝ :=
    fun R ξ Q => Matrix.mulVec R (fun i => d R ξ ⬝ᵥ Matrix.mulVec (Q i) (d R ξ))
  (∀ R ξ Q, W (-R) ξ Q = -W R ξ Q) ∧
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
      (R : Ω → Matrix (Fin K) (Fin n) ℝ) (ξ : Ω → Ξ) (Q : Ω → Fin n → Matrix (Fin P) (Fin P) ℝ)
      (r' : Ω → Fin K → ℝ),
    Measurable (fun x : Matrix (Fin K) (Fin n) ℝ × Ξ => d x.1 x.2) →
    IdentDistrib (fun ω => (R ω, ξ ω, Q ω, r' ω)) (fun ω => (-R ω, ξ ω, Q ω, r' ω)) →
    ∫ ω, r' ω ⬝ᵥ W (R ω) (ξ ω) (Q ω) = 0)) ∧
(∀ {K n P B : ℕ} (ψ : (Fin P → ℝ) → Fin P → ℝ) (η : ℝ),
  (∀ g, ψ (-g) = -ψ g) →
  let d : Matrix (Fin K) (Fin n) ℝ → (Fin B → Matrix (Fin n) (Fin P) ℝ) × (Fin B → Fin K → ℝ) → Fin P → ℝ :=
    fun R ξ => η • ψ (∑ b, Matrix.mulVec (R * ξ.1 b).transpose (ξ.2 b))
  (∀ R ξ, d (-R) ξ = -d R ξ) ∧
  (∀ R ξ (L' : Matrix (Fin n) (Fin P) ℝ), -Matrix.mulVec (-R * L') (d (-R) ξ) = -Matrix.mulVec (R * L') (d R ξ)) ∧
  (Measurable ψ → Measurable (fun x : Matrix (Fin K) (Fin n) ℝ ×
      ((Fin B → Matrix (Fin n) (Fin P) ℝ) × (Fin B → Fin K → ℝ)) => d x.1 x.2))) ∧
(""" + PROBABILITY + """ {K n : ℕ} (R : Ω → Matrix (Fin K) (Fin n) ℝ)
    (A : Ω → Matrix (Fin n) (Fin n) ℝ) (h : Ω → Fin n → ℝ) (H : Matrix (Fin K) (Fin K) ℝ),
  IdentDistrib (fun ω => (R ω, A ω, h ω)) (fun ω => (-R ω, A ω, h ω)) →
  ∀ k, ∫ ω, Matrix.mulVec (R ω * A ω * (R ω).transpose * H) (Matrix.mulVec (R ω) (h ω)) k = 0)
""",
)

TRANSFER_EXPLICIT = Claim(
    name="transfer_explicit",
    used_by=("assumptions.EXACT_B_NO_RATE (P114's transfer theorem behind its proved O(n^-1/2) rate, with explicit "
             "constants; `tp.kappa.FirstStep`'s error carries no such width term. For (6.3) the engine checks only the "
             "hypothesis: `tp.kernel.ExactGain.kappa` refuses at a <= error + t se and otherwise reports this quotient bound as `Kappa.error`; "
             "P114 (6.1)-(6.3))"),
    statement=("(1) Quotient (P114 (6.3)): A_inf >= a_* > delta_A >= |A_n - A_inf| and |B_n - B_inf| <= delta_B give "
               "|B_n / A_n - B_inf / A_inf| <= (delta_B + |kappa_inf| delta_A) / (a_* - delta_A); the roles are "
               "symmetric (a_* bounds whichever pair is the reference). (2) Transfer (P114 (6.1)-(6.2)), K >= 2 "
               "(||H0|| <= 1/2 and |r0|^2 <= 2 use it): realised logits f with E|f|^2 <= K/n (a unit-gain final norm before a BP "
               "readout gives it; taken as a hypothesis here), realised residual r_n = p(f) - e_y, uniform-logit "
               "residual r0 = u - e_y, a coupling with E|T_n - T_inf|^2 <= e^2, E|T_n|^4 <= U^4, E|W_n|^2 <= M^2, "
               "E|W_n - W_n^0| <= d_n and E[r0^T W_n^0] = 0 (a hypothesis, discharged by `parity_t_even_w_odd` (1) for "
               "W^0 = R (d^T Q_i d)_i with d odd in R, e.g. its (2) batch-gradient step, under a flip-invariant law "
               "of (R, jets, residuals)), the integrands integrable: "
               "|E r_n^T T_n - E r0^T T_inf| <= sqrt 2 e + U sqrt K / (2 sqrt n) and "
               "|E T_n^T H(f) T_n + E r_n^T W_n - E T_inf^T H0 T_inf| <= U e + e^2 / 2 + (sqrt K / sqrt n)(3 U^2 / 2 "
               "+ M / 2) + sqrt 2 d_n (A, B with the sign convention A = -E r^T T dropped: |A_n - A_inf| is the "
               "same). The constants are loose (P114's referee: by about sqrt n)."),
    terms=(),
    lean_identity="""
(∀ {Ai Bi An Bn δA δB aS : ℝ}, aS ≤ Ai → |An - Ai| ≤ δA → |Bn - Bi| ≤ δB → δA < aS →
  |Bn / An - Bi / Ai| ≤ (δB + |Bi / Ai| * δA) / (aS - δA)) ∧
(""" + PROBABILITY + """ {K : ℕ} (n e U M dn : ℝ) (y : Ω → Fin K) (f Tn Ti Wn W0 : Ω → Fin K → ℝ),
  2 ≤ K → 0 < n → 0 ≤ e → 0 ≤ U → 0 ≤ M →
  let p : (Fin K → ℝ) → Fin K → ℝ := fun z i => Real.exp (z i) / ∑ j, Real.exp (z j)
  let H : (Fin K → ℝ) → Matrix (Fin K) (Fin K) ℝ := fun z => Matrix.diagonal (p z) - Matrix.vecMulVec (p z) (p z)
  let u : Fin K → ℝ := fun _ => (K : ℝ)⁻¹
  let H0 : Matrix (Fin K) (Fin K) ℝ := Matrix.diagonal u - Matrix.vecMulVec u u
  let rn : Ω → Fin K → ℝ := fun ω => p (f ω) - Pi.single (y ω) 1
  let r0 : Ω → Fin K → ℝ := fun ω => u - Pi.single (y ω) 1
  Integrable (fun ω => f ω ⬝ᵥ f ω) → ∫ ω, f ω ⬝ᵥ f ω ≤ K / n →
  Integrable (fun ω => (Tn ω ⬝ᵥ Tn ω) ^ 2) → ∫ ω, (Tn ω ⬝ᵥ Tn ω) ^ 2 ≤ U ^ 4 →
  Integrable (fun ω => (Tn ω - Ti ω) ⬝ᵥ (Tn ω - Ti ω)) → ∫ ω, (Tn ω - Ti ω) ⬝ᵥ (Tn ω - Ti ω) ≤ e ^ 2 →
  Integrable (fun ω => Wn ω ⬝ᵥ Wn ω) → ∫ ω, Wn ω ⬝ᵥ Wn ω ≤ M ^ 2 →
  Integrable (fun ω => Real.sqrt ((Wn ω - W0 ω) ⬝ᵥ (Wn ω - W0 ω))) →
  ∫ ω, Real.sqrt ((Wn ω - W0 ω) ⬝ᵥ (Wn ω - W0 ω)) ≤ dn →
  Integrable (fun ω => rn ω ⬝ᵥ Tn ω) → Integrable (fun ω => r0 ω ⬝ᵥ Ti ω) →
  Integrable (fun ω => Tn ω ⬝ᵥ Matrix.mulVec (H (f ω)) (Tn ω)) → Integrable (fun ω => Ti ω ⬝ᵥ Matrix.mulVec H0 (Ti ω)) →
  Integrable (fun ω => rn ω ⬝ᵥ Wn ω) → Integrable (fun ω => r0 ω ⬝ᵥ W0 ω) → ∫ ω, r0 ω ⬝ᵥ W0 ω = 0 →
  |(∫ ω, rn ω ⬝ᵥ Tn ω) - ∫ ω, r0 ω ⬝ᵥ Ti ω| ≤ Real.sqrt 2 * e + U * Real.sqrt K / (2 * Real.sqrt n) ∧
    |((∫ ω, Tn ω ⬝ᵥ Matrix.mulVec (H (f ω)) (Tn ω)) + ∫ ω, rn ω ⬝ᵥ Wn ω) - ∫ ω, Ti ω ⬝ᵥ Matrix.mulVec H0 (Ti ω)|
      ≤ U * e + e ^ 2 / 2 + Real.sqrt K / Real.sqrt n * (3 / 2 * U ^ 2 + M / 2) + Real.sqrt 2 * dn)
""",
)

CLAIMS = (KERNEL_BATCH_CONTRACTIONS, GRAM_GJG_MOMENT, SOFTMAX_HESSIAN_LIPSCHITZ, PSD_NULL_IFF,
          BALANCED_SIGNATURE_GRADIENT_ZERO, PARITY_T_EVEN_W_ODD, TRANSFER_EXPLICIT)

__all__ = claim_exports(globals())
