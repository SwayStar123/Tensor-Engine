/- Shampoo's step bound on general matrices (`shampoo_step_bound`, `calculus.Kronecker.also_reads`): the step
   (L̂ + εI)^(-1/4) M̂ (R̂ + εI)^(-1/4) has ℓ² operator norm at most `adam_step_bound`'s constant for any
   (non-square, non-commuting) gradients. Each lag's gradient obeys L̂ ⪰ u G Gᵀ, R̂ ⪰ u Gᵀ G; A² ⪯ B² gives A ⪯ B
   (`posSemidef_sub_of_sq`), so u Gᵀ(L̂+ε)^(-1/2) G ⪯ (R̂+ε)^(1/2) and ‖lag‖ ≤ 1/√u; the lags sum by the triangle
   inequality.
   Scope, narrower than the claim's: e_left = e_right = 1/4 only (the claim reads any split with
   e_left + e_right = 1/2); ε > 0 for the functional-calculus roots (`shampoo_step_opNorm_le`; the claim has ε ≥ 0,
   which only `step_opNorm_le_of_roots` covers, given positive definite roots); fresh roots only, statistics and
   roots of the same step (`every` = 1: the executed default `Kronecker.every` = 10 is not covered). Not a conjunct
   of `shampoo_step_bound_identity` (the common-basis slice), so it carries no credit. Imported and axiom-checked by
   `Proofs/Core/Axioms.lean`. -/
import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Analysis.Matrix.Order
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.SpecialFunctions.ContinuousFunctionalCalculus.Rpow.Basic

open Matrix
open scoped MatrixOrder Matrix.Norms.L2Operator

namespace TensorEngine.ShampooOperator

variable {m n : Type*} [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

omit [DecidableEq m] in
private lemma symm_dot {B : Matrix m m ℝ} (hB : B.IsHermitian) (x y : m → ℝ) :
    x ⬝ᵥ (B *ᵥ y) = (B *ᵥ x) ⬝ᵥ y := by
  have hT : Bᵀ = B := by
    have := hB.eq
    rwa [conjTranspose_eq_transpose_of_trivial] at this
  rw [dotProduct_mulVec, ← mulVec_transpose, hT]

/-- Operator monotonicity of the square root, in squared form: A² ≤ B² gives A ≤ B (A ⪰ 0, B ≻ 0). -/
lemma posSemidef_sub_of_sq {A B : Matrix m m ℝ} (hA : A.PosSemidef) (hB : B.PosDef)
    (h : (B * B - A * A).PosSemidef) : (B - A).PosSemidef := by
  have hH : (B - A).IsHermitian := hB.isHermitian.sub hA.isHermitian
  rw [hH.posSemidef_iff_eigenvalues_nonneg]
  intro i
  set x : m → ℝ := ⇑(hH.eigenvectorBasis i) with hx
  have hxne : x ≠ 0 := by
    intro h0
    apply (hH.eigenvectorBasis).orthonormal.ne_zero i
    ext j
    exact congrFun h0 j
  have hev : (B - A) *ᵥ x = hH.eigenvalues i • x := hH.mulVec_eigenvectorBasis i
  have hb : B *ᵥ x = A *ᵥ x + hH.eigenvalues i • x := by
    rw [← hev, sub_mulVec]
    abel
  have hq := h.dotProduct_mulVec_nonneg x
  have hpos := hB.dotProduct_mulVec_pos hxne
  have hnn := hA.dotProduct_mulVec_nonneg x
  rw [star_trivial] at hq hpos hnn
  have key : x ⬝ᵥ ((B * B - A * A) *ᵥ x)
      = hH.eigenvalues i * (x ⬝ᵥ (B *ᵥ x) + x ⬝ᵥ (A *ᵥ x)) := by
    rw [sub_mulVec, dotProduct_sub, ← mulVec_mulVec, ← mulVec_mulVec, symm_dot hB.isHermitian,
      symm_dot hA.isHermitian x (A *ᵥ x), hb]
    simp only [dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul]
    rw [dotProduct_comm x (A *ᵥ x)]
    ring
  rw [key] at hq
  change 0 ≤ hH.eigenvalues i
  by_contra hneg
  have := mul_neg_of_neg_of_pos (not_le.mp hneg) (add_pos_of_pos_of_nonneg hpos hnn)
  linarith

omit [Fintype m] [DecidableEq m] in
private lemma transpose_eq {B : Matrix m m ℝ} (hB : B.IsHermitian) : Bᵀ = B := by
  have := hB.eq
  rwa [conjTranspose_eq_transpose_of_trivial] at this

private lemma mul_self_posDef {P : Matrix m m ℝ} (hP : P.PosDef) : (P * P).PosDef := by
  have h := PosDef.conjTranspose_mul_mul_same (B := P) (PosDef.one (n := m) (R := ℝ))
    (Matrix.mulVec_injective_of_isUnit hP.isUnit)
  rwa [Matrix.mul_one, hP.isHermitian.eq] at h

/-- One momentum lag: if (P²)² ⪰ u G Gᵀ and (Q²)² ⪰ u Gᵀ G then u Xᵀ X ⪯ 1 for X = P⁻¹ G Q⁻¹. -/
lemma lag_gram_le {P : Matrix m m ℝ} {Q : Matrix n n ℝ} (hP : P.PosDef) (hQ : Q.PosDef)
    (G : Matrix m n ℝ) {u : ℝ} (hu : 0 ≤ u)
    (hL : (P * P * (P * P) - u • (G * Gᵀ)).PosSemidef)
    (hR : (Q * Q * (Q * Q) - u • (Gᵀ * G)).PosSemidef) :
    (1 - u • ((P⁻¹ * G * Q⁻¹)ᵀ * (P⁻¹ * G * Q⁻¹))).PosSemidef := by
  set S := P * P with hSdef
  set T := Q * Q with hTdef
  have hS : S.PosDef := mul_self_posDef hP
  have hT : T.PosDef := mul_self_posDef hQ
  have hSi : S⁻¹.PosSemidef := hS.posSemidef.inv
  have hSiT : S⁻¹ᵀ = S⁻¹ := transpose_eq hSi.isHermitian
  have hSSi : S * S⁻¹ = 1 := Matrix.mul_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).mp hS.isUnit)
  have hSiS : S⁻¹ * S = 1 := Matrix.nonsing_inv_mul _ ((Matrix.isUnit_iff_isUnit_det _).mp hS.isUnit)
  set W := u • (Gᵀ * S⁻¹ * G) with hWdef
  have hW : W.PosSemidef := by
    have h := hSi.conjTranspose_mul_mul_same G
    rw [conjTranspose_eq_transpose_of_trivial] at h
    exact h.smul hu
  have hmid : (u • ((S⁻¹ * G)ᵀ * (S * S - u • (G * Gᵀ)) * (S⁻¹ * G))).PosSemidef := by
    have h := hL.conjTranspose_mul_mul_same (S⁻¹ * G)
    rw [conjTranspose_eq_transpose_of_trivial] at h
    exact h.smul hu
  have halg : T * T - W * W
      = (T * T - u • (Gᵀ * G)) + u • ((S⁻¹ * G)ᵀ * (S * S - u • (G * Gᵀ)) * (S⁻¹ * G)) := by
    have e1 : Gᵀ * S⁻¹ * (S * S) * (S⁻¹ * G) = Gᵀ * G := by
      rw [show Gᵀ * S⁻¹ * (S * S) * (S⁻¹ * G) = Gᵀ * (S⁻¹ * S) * (S * S⁻¹) * G by
        simp only [Matrix.mul_assoc], hSiS, hSSi, Matrix.mul_one, Matrix.mul_one]
    have e2 : W * W = u • (u • (Gᵀ * S⁻¹ * (G * Gᵀ) * (S⁻¹ * G))) := by
      simp only [hWdef, Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_assoc]
    rw [e2, transpose_mul, hSiT, Matrix.mul_sub, Matrix.sub_mul, e1, Matrix.mul_smul, Matrix.smul_mul,
      smul_sub]
    abel
  have hTW : (T - W).PosSemidef := posSemidef_sub_of_sq hW hT (halg ▸ hR.add hmid)
  have hQi : Q⁻¹ᵀ = Q⁻¹ := transpose_eq hQ.posSemidef.inv.isHermitian
  have hPi : P⁻¹ᵀ = P⁻¹ := transpose_eq hP.posSemidef.inv.isHermitian
  have hQQi : Q * Q⁻¹ = 1 := Matrix.mul_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).mp hQ.isUnit)
  have hQiQ : Q⁻¹ * Q = 1 := Matrix.nonsing_inv_mul _ ((Matrix.isUnit_iff_isUnit_det _).mp hQ.isUnit)
  have hfin := hTW.conjTranspose_mul_mul_same Q⁻¹
  rw [conjTranspose_eq_transpose_of_trivial, hQi] at hfin
  have hSinv : S⁻¹ = P⁻¹ * P⁻¹ := by rw [hSdef, Matrix.mul_inv_rev]
  convert hfin using 1
  rw [Matrix.mul_sub, Matrix.sub_mul]
  congr 1
  · rw [hTdef, show Q⁻¹ * (Q * Q) * Q⁻¹ = (Q⁻¹ * Q) * (Q * Q⁻¹) by simp only [Matrix.mul_assoc], hQiQ, hQQi,
      Matrix.mul_one]
  · rw [hWdef, hSinv, transpose_mul, transpose_mul, hQi, hPi]
    simp only [Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_assoc]

/-- One momentum lag in operator norm: ‖P⁻¹ G Q⁻¹‖ ≤ 1/√u. -/
lemma lag_opNorm_le {P : Matrix m m ℝ} {Q : Matrix n n ℝ} (hP : P.PosDef) (hQ : Q.PosDef)
    (G : Matrix m n ℝ) {u : ℝ} (hu : 0 < u)
    (hL : (P * P * (P * P) - u • (G * Gᵀ)).PosSemidef)
    (hR : (Q * Q * (Q * Q) - u • (Gᵀ * G)).PosSemidef) :
    ‖P⁻¹ * G * Q⁻¹‖ ≤ (Real.sqrt u)⁻¹ := by
  set X := P⁻¹ * G * Q⁻¹ with hX
  have hg := lag_gram_le hP hQ G hu.le hL hR
  rw [l2_opNorm_def]
  refine ContinuousLinearMap.opNorm_le_bound _ (inv_nonneg.mpr (Real.sqrt_nonneg _)) fun v => ?_
  have hq := hg.dotProduct_mulVec_nonneg v.ofLp
  rw [star_trivial, sub_mulVec, dotProduct_sub, one_mulVec, smul_mulVec, dotProduct_smul,
    ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose, transpose_transpose, smul_eq_mul] at hq
  rw [EuclideanSpace.norm_eq, EuclideanSpace.norm_eq, ← Real.sqrt_inv, ← Real.sqrt_mul (inv_nonneg.mpr hu.le)]
  apply Real.sqrt_le_sqrt
  have h1 : ∑ i, ‖v i‖ ^ 2 = v.ofLp ⬝ᵥ v.ofLp := by
    simp [dotProduct, pow_two]
  have h2 : ∑ i, ‖((toEuclideanLin.trans LinearMap.toContinuousLinearMap) X v) i‖ ^ 2
      = (X *ᵥ v.ofLp) ⬝ᵥ (X *ᵥ v.ofLp) := by
    simp [dotProduct, pow_two, toEuclideanLin]
  rw [h1, h2, inv_mul_eq_div, le_div_iff₀ hu]
  linarith

omit [Fintype m] [DecidableEq m] in
lemma ema_posSemidef {b2 : ℝ} (hb2 : 0 ≤ b2) (hb2' : b2 ≤ 1) (F L : ℕ → Matrix m m ℝ)
    (hF : ∀ t, (F t).PosSemidef) (h0 : L 0 = 0) (hstep : ∀ t, L (t + 1) = b2 • L t + (1 - b2) • F t) :
    ∀ t, (L t).PosSemidef := by
  intro t
  induction t with
  | zero => exact h0 ▸ PosSemidef.zero
  | succ s ih => exact hstep s ▸ (ih.smul hb2).add ((hF s).smul (sub_nonneg.mpr hb2'))

omit [Fintype m] [DecidableEq m] in
/-- A zero-initialised EMA of positive semidefinite terms dominates each lag's weighted term. -/
lemma ema_lag_le {b2 : ℝ} (hb2 : 0 ≤ b2) (hb2' : b2 ≤ 1) (F L : ℕ → Matrix m m ℝ)
    (hF : ∀ t, (F t).PosSemidef) (h0 : L 0 = 0) (hstep : ∀ t, L (t + 1) = b2 • L t + (1 - b2) • F t) :
    ∀ t k, k ≤ t → (L (t + 1) - ((1 - b2) * b2 ^ k) • F (t - k)).PosSemidef := by
  have hL := ema_posSemidef hb2 hb2' F L hF h0 hstep
  intro t
  induction t with
  | zero =>
    intro k hk
    obtain rfl : k = 0 := Nat.le_zero.mp hk
    have h : L 1 - ((1 - b2) * b2 ^ 0) • F (0 - 0) = b2 • L 0 := by
      rw [hstep 0, pow_zero, mul_one]
      abel
    exact h ▸ (hL 0).smul hb2
  | succ s ih =>
    intro k hk
    rcases k with _ | j
    · have h : L (s + 1 + 1) - ((1 - b2) * b2 ^ 0) • F (s + 1 - 0) = b2 • L (s + 1) := by
        rw [hstep (s + 1), pow_zero, mul_one, Nat.sub_zero]
        abel
      exact h ▸ (hL (s + 1)).smul hb2
    · have h : L (s + 1 + 1) - ((1 - b2) * b2 ^ (j + 1)) • F (s + 1 - (j + 1))
          = b2 • (L (s + 1) - ((1 - b2) * b2 ^ j) • F (s - j)) + (1 - b2) • F (s + 1) := by
        rw [hstep (s + 1), Nat.succ_sub_succ, smul_sub, smul_smul]
        have : b2 * ((1 - b2) * b2 ^ j) = (1 - b2) * b2 ^ (j + 1) := by ring
        rw [this]
        abel
      exact h ▸ ((ih j (Nat.le_of_succ_le_succ hk)).smul hb2).add ((hF (s + 1)).smul (sub_nonneg.mpr hb2'))

omit [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n] in
/-- The zero-initialised momentum as a sum over lags. -/
lemma momentum_lags (b1 : ℝ) (G M : ℕ → Matrix m n ℝ) (h0 : M 0 = 0)
    (hstep : ∀ t, M (t + 1) = b1 • M t + (1 - b1) • G t) :
    ∀ t, M (t + 1) = ∑ k ∈ Finset.range (t + 1), ((1 - b1) * b1 ^ k) • G (t - k) := by
  intro t
  induction t with
  | zero => simp [hstep 0, h0]
  | succ s ih =>
    rw [hstep (s + 1), Finset.sum_range_succ', ih, Finset.smul_sum]
    simp only [Nat.succ_sub_succ, pow_zero, mul_one, Nat.sub_zero, smul_smul]
    congr 1
    refine Finset.sum_congr rfl fun k _ => ?_
    congr 1
    ring

/-- The Shampoo step with fourth roots P, Q of the damped bias-corrected statistics, any gradients: its operator
    norm is at most `adam_step_bound`'s constant. -/
theorem step_opNorm_le_of_roots (b1 b2 ε : ℝ) (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 ≤ b2) (hb2' : b2 < 1)
    (hK : 0 < b2 ∨ b1 = 0) (hε : 0 ≤ ε) (G M : ℕ → Matrix m n ℝ) (L : ℕ → Matrix m m ℝ)
    (R : ℕ → Matrix n n ℝ) (hM0 : M 0 = 0) (hL0 : L 0 = 0) (hR0 : R 0 = 0)
    (hM : ∀ t, M (t + 1) = b1 • M t + (1 - b1) • G t)
    (hL : ∀ t, L (t + 1) = b2 • L t + (1 - b2) • (G t * (G t)ᵀ))
    (hR : ∀ t, R (t + 1) = b2 • R t + (1 - b2) • ((G t)ᵀ * G t)) (t : ℕ)
    {P : Matrix m m ℝ} {Q : Matrix n n ℝ} (hP : P.PosDef) (hQ : Q.PosDef)
    (hPL : P * P * (P * P) = (1 - b2 ^ (t + 1))⁻¹ • L (t + 1) + ε • 1)
    (hQR : Q * Q * (Q * Q) = (1 - b2 ^ (t + 1))⁻¹ • R (t + 1) + ε • 1) :
    ‖P⁻¹ * ((1 - b1 ^ (t + 1))⁻¹ • M (t + 1)) * Q⁻¹‖
      ≤ (1 - b1) / (1 - b1 ^ (t + 1)) * Real.sqrt ((1 - b2 ^ (t + 1)) / (1 - b2))
          * ∑ k ∈ Finset.range (t + 1), (b1 / Real.sqrt b2) ^ k := by
  have hd1 : 0 < 1 - b1 ^ (t + 1) := sub_pos.mpr (pow_lt_one₀ hb1 hb1' (Nat.succ_ne_zero t))
  have hd2 : 0 < 1 - b2 ^ (t + 1) := sub_pos.mpr (pow_lt_one₀ hb2 hb2' (Nat.succ_ne_zero t))
  have h1b1 : 0 < 1 - b1 := sub_pos.mpr hb1'
  have h1b2 : 0 < 1 - b2 := sub_pos.mpr hb2'
  have hFL : ∀ s, (G s * (G s)ᵀ).PosSemidef := fun s => by
    have := posSemidef_self_mul_conjTranspose (G s)
    rwa [conjTranspose_eq_transpose_of_trivial] at this
  have hFR : ∀ s, ((G s)ᵀ * G s).PosSemidef := fun s => by
    have := posSemidef_conjTranspose_mul_self (G s)
    rwa [conjTranspose_eq_transpose_of_trivial] at this
  have hsum : P⁻¹ * ((1 - b1 ^ (t + 1))⁻¹ • M (t + 1)) * Q⁻¹
      = ∑ k ∈ Finset.range (t + 1),
          ((1 - b1 ^ (t + 1))⁻¹ * ((1 - b1) * b1 ^ k)) • (P⁻¹ * G (t - k) * Q⁻¹) := by
    rw [momentum_lags b1 G M hM0 hM t, Finset.smul_sum, Matrix.mul_sum, Matrix.sum_mul]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [smul_smul, Matrix.mul_smul, Matrix.smul_mul]
  rw [hsum, Finset.mul_sum]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun k hk => ?_)
  have hkt : k ≤ t := Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)
  set K := (1 - b1) / (1 - b1 ^ (t + 1)) * Real.sqrt ((1 - b2 ^ (t + 1)) / (1 - b2)) with hKdef
  have hKnn : 0 ≤ K := by positivity
  rw [norm_smul, Real.norm_eq_abs]
  by_cases hbk : b1 ^ k = 0
  · rw [hbk]
    simp only [mul_zero, abs_zero, zero_mul]
    exact mul_nonneg hKnn (pow_nonneg (div_nonneg hb1 (Real.sqrt_nonneg _)) _)
  have hb2k : 0 < b2 ^ k := by
    rcases Nat.eq_zero_or_pos k with rfl | hkpos
    · simp
    · have hb1ne : b1 ≠ 0 := fun h => hbk (by rw [h, zero_pow hkpos.ne'])
      exact pow_pos (hK.resolve_right hb1ne) k
  set u := (1 - b2 ^ (t + 1))⁻¹ * ((1 - b2) * b2 ^ k) with hu
  have hupos : 0 < u := by positivity
  have hLu : (P * P * (P * P) - u • (G (t - k) * (G (t - k))ᵀ)).PosSemidef := by
    have h : P * P * (P * P) - u • (G (t - k) * (G (t - k))ᵀ)
        = (1 - b2 ^ (t + 1))⁻¹ • (L (t + 1) - ((1 - b2) * b2 ^ k) • (G (t - k) * (G (t - k))ᵀ))
          + ε • 1 := by
      rw [hPL, hu, ← smul_smul, smul_sub]
      abel
    exact h ▸ ((ema_lag_le hb2 hb2'.le _ L hFL hL0 hL t k hkt).smul (inv_nonneg.mpr hd2.le)).add
      (PosSemidef.one.smul hε)
  have hRu : (Q * Q * (Q * Q) - u • ((G (t - k))ᵀ * G (t - k))).PosSemidef := by
    have h : Q * Q * (Q * Q) - u • ((G (t - k))ᵀ * G (t - k))
        = (1 - b2 ^ (t + 1))⁻¹ • (R (t + 1) - ((1 - b2) * b2 ^ k) • ((G (t - k))ᵀ * G (t - k)))
          + ε • 1 := by
      rw [hQR, hu, ← smul_smul, smul_sub]
      abel
    exact h ▸ ((ema_lag_le hb2 hb2'.le _ R hFR hR0 hR t k hkt).smul (inv_nonneg.mpr hd2.le)).add
      (PosSemidef.one.smul hε)
  have hX := lag_opNorm_le hP hQ (G (t - k)) hupos hLu hRu
  have hcoef : 0 ≤ (1 - b1 ^ (t + 1))⁻¹ * ((1 - b1) * b1 ^ k) := by positivity
  rw [abs_of_nonneg hcoef]
  refine (mul_le_mul_of_nonneg_left hX hcoef).trans (le_of_eq ?_)
  set s := Real.sqrt b2 ^ k with hs
  have hsq : Real.sqrt (b2 ^ k) = s := by
    rw [hs, Real.sqrt_eq_iff_mul_self_eq hb2k.le (pow_nonneg (Real.sqrt_nonneg _) _), ← mul_pow,
      Real.mul_self_sqrt hb2]
  have hspos : 0 < s := hsq ▸ Real.sqrt_pos.mpr hb2k
  set w := Real.sqrt ((1 - b2 ^ (t + 1))⁻¹ * (1 - b2)) with hw
  have hwpos : 0 < w := Real.sqrt_pos.mpr (by positivity)
  have hsu : Real.sqrt u = w * s := by
    rw [hu, ← mul_assoc, Real.sqrt_mul (by positivity), hsq]
  have hwinv : Real.sqrt ((1 - b2 ^ (t + 1)) / (1 - b2)) = w⁻¹ := by
    rw [hw, ← Real.sqrt_inv]
    congr 1
    field_simp
  rw [hKdef, hsu, hwinv, div_pow, ← hs]
  field_simp

/-- The damped inverse fourth root of a positive semidefinite statistic, as the continuous functional calculus,
    is the inverse of a positive definite fourth root of A + ε. -/
lemma exists_root {A : Matrix m m ℝ} (hA : A.PosSemidef) {ε : ℝ} (hε : 0 < ε) :
    ∃ P : Matrix m m ℝ, P.PosDef ∧ P * P * (P * P) = A + ε • 1
      ∧ P⁻¹ = cfc (fun x : ℝ => (x + ε) ^ (-(1 / 4 : ℝ))) A := by
  have hsa : IsSelfAdjoint A := hA.isHermitian.isSelfAdjoint
  have hspec : ∀ x ∈ spectrum ℝ A, 0 < x + ε := fun x hx =>
    add_pos_of_nonneg_of_pos (spectrum_nonneg_of_nonneg hA.nonneg hx) hε
  have hf : ContinuousOn (fun x : ℝ => (x + ε) ^ (1 / 4 : ℝ)) (spectrum ℝ A) :=
    ((continuous_id.add continuous_const).continuousOn).rpow_const fun x hx => Or.inl (hspec x hx).ne'
  have hg : ContinuousOn (fun x : ℝ => (x + ε) ^ (-(1 / 4 : ℝ))) (spectrum ℝ A) :=
    ((continuous_id.add continuous_const).continuousOn).rpow_const fun x hx => Or.inl (hspec x hx).ne'
  refine ⟨cfc (fun x : ℝ => (x + ε) ^ (1 / 4 : ℝ)) A, ?_, ?_, ?_⟩
  · rw [← isStrictlyPositive_iff_posDef, cfc_isStrictlyPositive_iff _ _ hf hsa]
    exact fun x hx => Real.rpow_pos_of_pos (hspec x hx) _
  · rw [← cfc_mul _ _ A hf hf, ← cfc_mul (fun x : ℝ => (x + ε) ^ (1 / 4 : ℝ) * (x + ε) ^ (1 / 4 : ℝ))
        (fun x : ℝ => (x + ε) ^ (1 / 4 : ℝ) * (x + ε) ^ (1 / 4 : ℝ)) A (hf.mul hf) (hf.mul hf),
      cfc_congr (g := fun x : ℝ => x + ε) fun x hx => ?_, cfc_add_const ε (fun x : ℝ => x) A,
      cfc_id' ℝ A, Algebra.algebraMap_eq_smul_one]
    have h := hspec x hx
    change (x + ε) ^ (1 / 4 : ℝ) * (x + ε) ^ (1 / 4 : ℝ) * ((x + ε) ^ (1 / 4 : ℝ) * (x + ε) ^ (1 / 4 : ℝ))
      = x + ε
    rw [← Real.rpow_add h, ← Real.rpow_add h]
    norm_num
  · apply Matrix.inv_eq_right_inv
    rw [← cfc_mul _ _ A hf hg, cfc_congr (g := fun _ : ℝ => (1 : ℝ)) fun x hx => ?_, cfc_const_one ℝ A]
    change (x + ε) ^ (1 / 4 : ℝ) * (x + ε) ^ (-(1 / 4 : ℝ)) = 1
    rw [← Real.rpow_add (hspec x hx)]
    norm_num

/-- The executed Shampoo step with fresh inverse fourth roots, (L̂ + εI)^(-1/4) M̂ (R̂ + εI)^(-1/4) with L̂, R̂ the
    bias-corrected EMAs of G Gᵀ, Gᵀ G and M̂ the bias-corrected momentum, on ANY gradient matrices: its ℓ² operator
    norm is at most `adam_step_bound`'s constant (the bound `shampoo_step_bound_identity` proves entrywise on
    gradients diagonal in a common basis). -/
theorem shampoo_step_opNorm_le (b1 b2 ε : ℝ) (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 ≤ b2) (hb2' : b2 < 1)
    (hK : 0 < b2 ∨ b1 = 0) (hε : 0 < ε) (G M : ℕ → Matrix m n ℝ) (L : ℕ → Matrix m m ℝ)
    (R : ℕ → Matrix n n ℝ) (hM0 : M 0 = 0) (hL0 : L 0 = 0) (hR0 : R 0 = 0)
    (hM : ∀ t, M (t + 1) = b1 • M t + (1 - b1) • G t)
    (hL : ∀ t, L (t + 1) = b2 • L t + (1 - b2) • (G t * (G t)ᵀ))
    (hR : ∀ t, R (t + 1) = b2 • R t + (1 - b2) • ((G t)ᵀ * G t)) (t : ℕ) :
    ‖cfc (fun x : ℝ => (x + ε) ^ (-(1 / 4 : ℝ))) ((1 - b2 ^ (t + 1))⁻¹ • L (t + 1))
        * ((1 - b1 ^ (t + 1))⁻¹ • M (t + 1))
        * cfc (fun x : ℝ => (x + ε) ^ (-(1 / 4 : ℝ))) ((1 - b2 ^ (t + 1))⁻¹ • R (t + 1))‖
      ≤ (1 - b1) / (1 - b1 ^ (t + 1)) * Real.sqrt ((1 - b2 ^ (t + 1)) / (1 - b2))
          * ∑ k ∈ Finset.range (t + 1), (b1 / Real.sqrt b2) ^ k := by
  have hd2 : 0 ≤ (1 - b2 ^ (t + 1))⁻¹ :=
    inv_nonneg.mpr (sub_nonneg.mpr (pow_le_one₀ hb2 hb2'.le))
  have hLp : ((1 - b2 ^ (t + 1))⁻¹ • L (t + 1)).PosSemidef := by
    refine (ema_posSemidef hb2 hb2'.le _ L (fun s => ?_) hL0 hL (t + 1)).smul hd2
    have := posSemidef_self_mul_conjTranspose (G s)
    rwa [conjTranspose_eq_transpose_of_trivial] at this
  have hRp : ((1 - b2 ^ (t + 1))⁻¹ • R (t + 1)).PosSemidef := by
    refine (ema_posSemidef hb2 hb2'.le _ R (fun s => ?_) hR0 hR (t + 1)).smul hd2
    have := posSemidef_conjTranspose_mul_self (G s)
    rwa [conjTranspose_eq_transpose_of_trivial] at this
  obtain ⟨P, hP, hPL, hPi⟩ := exists_root hLp hε
  obtain ⟨Q, hQ, hQR, hQi⟩ := exists_root hRp hε
  rw [← hPi, ← hQi]
  exact step_opNorm_le_of_roots b1 b2 ε hb1 hb1' hb2 hb2' hK hε.le G M L R hM0 hL0 hR0 hM hL hR t hP hQ hPL hQR

end TensorEngine.ShampooOperator

#print axioms TensorEngine.ShampooOperator.shampoo_step_opNorm_le
