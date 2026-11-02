/- E ψ(X), X ~ N(0, S), is differentiable in a nondegenerate covariance S, with
   ∂/∂S_ab = ½ Cov(ψ(X), (S⁻¹X)_a (S⁻¹X)_b). -/
import TensorEngine.Proofs.CLT.GaussianDensity
import Mathlib.Analysis.Calculus.Gradient.Basic
import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Gaussian.FourierTransform

open MeasureTheory ProbabilityTheory Matrix Filter Topology
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.CLT

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The symmetric matrix with entries read from a vector over index pairs. -/
def covMat (v : EuclideanSpace ℝ (ι × ι)) : Matrix ι ι ℝ :=
  Matrix.of fun a b => (v (a, b) + v (b, a)) / 2

/-- A matrix as a vector over index pairs. -/
def covVec (S : Matrix ι ι ℝ) : EuclideanSpace ℝ (ι × ι) :=
  WithLp.toLp 2 fun ab => S ab.1 ab.2

omit [Fintype ι] [DecidableEq ι] in
lemma covMat_covVec {S : Matrix ι ι ℝ} (hS : S.IsSymm) : covMat (covVec S) = S := by
  ext a b
  simp [covMat, covVec, hS.apply a b]

omit [Fintype ι] [DecidableEq ι] in
lemma continuous_covMat : Continuous (covMat : EuclideanSpace ℝ (ι × ι) → Matrix ι ι ℝ) := by
  refine continuous_matrix fun a b => ?_
  unfold covMat
  simp only [Matrix.of_apply]
  fun_prop

/-- covMat as a continuous linear map to operators. -/
def covOp : EuclideanSpace ℝ (ι × ι) →L[ℝ] (EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι) :=
  LinearMap.toContinuousLinearMap
    { toFun := fun v => Matrix.toEuclideanCLM (n := ι) (𝕜 := ℝ) (covMat v)
      map_add' := fun v w => by
        rw [← map_add]
        congr 1
        ext a b
        simp [covMat]
        ring
      map_smul' := fun c v => by
        rw [RingHom.id_apply, ← map_smul]
        congr 1
        ext a b
        simp [covMat]
        ring }

/-- Ring inverse of an operator matrix is the matrix inverse. -/
lemma ringInverse_toEuclideanCLM {M : Matrix ι ι ℝ} (hM : IsUnit M) :
    Ring.inverse (Matrix.toEuclideanCLM (n := ι) (𝕜 := ℝ) M) =
      Matrix.toEuclideanCLM (n := ι) (𝕜 := ℝ) M⁻¹ := by
  have h1 : Matrix.toEuclideanCLM (n := ι) (𝕜 := ℝ) M *
      Matrix.toEuclideanCLM (n := ι) (𝕜 := ℝ) M⁻¹ = 1 := by
    rw [← map_mul, Matrix.mul_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 hM), map_one]
  have hu : IsUnit (Matrix.toEuclideanCLM (n := ι) (𝕜 := ℝ) M) := hM.map _
  obtain ⟨u, hu⟩ := hu
  rw [← hu, Ring.inverse_unit]
  rw [← hu] at h1
  exact Units.inv_eq_of_mul_eq_one_right h1

/-- The inverse of `covMat v` as an operator. -/
def invOp (v : EuclideanSpace ℝ (ι × ι)) : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι :=
  Ring.inverse (covOp v)

omit [Fintype ι] [DecidableEq ι] in
/-- `covMat` symmetrises. -/
lemma covMat_isSymm (v : EuclideanSpace ℝ (ι × ι)) : (covMat v).IsSymm := by
  ext a b
  simp [covMat]
  ring

lemma invOp_eq {v : EuclideanSpace ℝ (ι × ι)} (hv : (covMat v).PosDef) :
    invOp v = Matrix.toEuclideanCLM (n := ι) (𝕜 := ℝ) (covMat v)⁻¹ := by
  rw [invOp, ← ringInverse_toEuclideanCLM hv.isUnit]
  rfl

lemma invOp_apply {v : EuclideanSpace ℝ (ι × ι)} (hv : (covMat v).PosDef) (x : EuclideanSpace ℝ ι) :
    (invOp v x).ofLp = (covMat v)⁻¹ *ᵥ x.ofLp := by
  rw [invOp_eq hv]
  rfl

/-- The inverse operator is self-adjoint. -/
lemma inner_invOp_left {v : EuclideanSpace ℝ (ι × ι)} (hv : (covMat v).PosDef)
    (x y : EuclideanSpace ℝ ι) : ⟪invOp v x, y⟫_ℝ = ⟪x, invOp v y⟫_ℝ := by
  have hP : ((covMat v)⁻¹).IsSymm := (covMat_isSymm v).inv
  rw [invOp_eq hv, real_inner_comm, Matrix.inner_toEuclideanCLM, Matrix.inner_toEuclideanCLM,
    Matrix.dotProduct_mulVec, ← Matrix.vecMul_transpose, hP.eq, dotProduct_comm]

/-- `w wᵀ` as a vector over index pairs. -/
def outerVec (w : EuclideanSpace ℝ ι) : EuclideanSpace ℝ (ι × ι) :=
  WithLp.toLp 2 fun ab => w.ofLp ab.1 * w.ofLp ab.2

omit [DecidableEq ι] in
lemma norm_outerVec (w : EuclideanSpace ℝ ι) : ‖outerVec w‖ = ‖w‖ ^ 2 := by
  have h : ‖outerVec w‖ ^ 2 = (‖w‖ ^ 2) ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq, sq (‖w‖ ^ 2), EuclideanSpace.norm_sq_eq, Finset.sum_mul_sum,
      ← Finset.sum_product']
    simp [outerVec, mul_pow]
  exact (pow_left_inj₀ (norm_nonneg _) (by positivity) two_ne_zero).1 h

/-- The quadratic form of `covMat h` at `w` is the pairing of `h` with `w wᵀ`. -/
lemma inner_covOp (w : EuclideanSpace ℝ ι) (h : EuclideanSpace ℝ (ι × ι)) :
    ⟪w, covOp h w⟫_ℝ = ⟪outerVec w, h⟫_ℝ := by
  change ⟪w, Matrix.toEuclideanCLM (n := ι) (𝕜 := ℝ) (covMat h) w⟫_ℝ = _
  rw [Matrix.inner_toEuclideanCLM]
  simp only [dotProduct, Matrix.mulVec, covMat, Matrix.of_apply, PiLp.inner_apply, outerVec]
  simp only [Fintype.sum_prod_type, RCLike.inner_apply, conj_trivial]
  have h2 : ∑ a, ∑ b, w.ofLp a * (h.ofLp (b, a) / 2 * w.ofLp b) =
      ∑ a, ∑ b, w.ofLp a * (h.ofLp (a, b) / 2 * w.ofLp b) := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
    ring
  calc _ = ∑ a, ∑ b, w.ofLp a * (h.ofLp (a, b) / 2 * w.ofLp b) +
        ∑ a, ∑ b, w.ofLp a * (h.ofLp (b, a) / 2 * w.ofLp b) := by
        simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
        ring
    _ = _ := by
        rw [h2, ← two_mul, Finset.mul_sum]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun b _ => ?_
        ring

/-- Derivative of matrix inversion along `covMat`: `-M⁻¹ (covMat h) M⁻¹`. -/
lemma hasFDerivAt_invOp {v : EuclideanSpace ℝ (ι × ι)} (hv : (covMat v).PosDef) :
    ∃ D : EuclideanSpace ℝ (ι × ι) →L[ℝ] (EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι),
      HasFDerivAt invOp D v ∧ ∀ h, D h = -(invOp v * covOp h * invOp v) := by
  obtain ⟨u, hu⟩ := hv.isUnit.map (Matrix.toEuclideanCLM (n := ι) (𝕜 := ℝ))
  have h := hasFDerivAt_ringInverse (𝕜 := ℝ) u
  have hcov : (u : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι) = covOp v := hu
  have hinv : ((u⁻¹ : Units _) : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι) = invOp v := by
    rw [invOp, ← hcov, Ring.inverse_unit]
  rw [hcov, hinv] at h
  exact ⟨_, h.comp v (covOp (ι := ι)).hasFDerivAt, fun k => by simp⟩

/-- The exponent of the unnormalised density: `yᵀ (covMat v)⁻¹ y`. -/
def quad (v : EuclideanSpace ℝ (ι × ι)) (y : EuclideanSpace ℝ ι) : ℝ := ⟪y, invOp v y⟫_ℝ

lemma hasFDerivAt_quad {v : EuclideanSpace ℝ (ι × ι)} (hv : (covMat v).PosDef)
    (y : EuclideanSpace ℝ ι) :
    HasFDerivAt (fun v => quad v y) (-innerSL ℝ (outerVec (invOp v y))) v := by
  obtain ⟨D, hD, hD'⟩ := hasFDerivAt_invOp hv
  let L : (EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι) →L[ℝ] ℝ :=
    (innerSL ℝ y).comp (ContinuousLinearMap.apply ℝ _ y)
  have h : HasFDerivAt (fun v => quad v y) (L.comp D) v := L.hasFDerivAt.comp v hD
  refine h.congr_fderiv ?_
  ext h
  simp only [L, hD', ContinuousLinearMap.comp_apply, ContinuousLinearMap.apply_apply,
    innerSL_apply_apply, _root_.neg_apply, inner_neg_right, mul_apply_eq_comp]
  rw [← inner_invOp_left hv, inner_covOp]

/-- Positive definite matrices are uniformly positive. -/
lemma exists_lower_bound {S : Matrix ι ι ℝ} (hS : S.PosDef) :
    ∃ c : ℝ, 0 < c ∧ ∀ y : EuclideanSpace ℝ ι,
      c * ‖y‖ ^ 2 ≤ ⟪y, Matrix.toEuclideanCLM (n := ι) (𝕜 := ℝ) S y⟫_ℝ := by
  set T := Matrix.toEuclideanCLM (n := ι) (𝕜 := ℝ) S
  have hpos : ∀ y : EuclideanSpace ℝ ι, y ≠ 0 → 0 < ⟪y, T y⟫_ℝ := fun y hy => by
    rw [Matrix.inner_toEuclideanCLM]
    simpa using hS.dotProduct_mulVec_pos (x := y.ofLp) (by simpa using hy)
  have hhom : ∀ (a : ℝ) (y : EuclideanSpace ℝ ι), ⟪a • y, T (a • y)⟫_ℝ = a ^ 2 * ⟪y, T y⟫_ℝ := by
    intro a y
    rw [map_smul, inner_smul_left, inner_smul_right]
    simp
    ring
  by_cases hne : ∃ u : EuclideanSpace ℝ ι, ‖u‖ = 1
  · obtain ⟨u0, hu0, hmin⟩ := (isCompact_sphere (0 : EuclideanSpace ℝ ι) 1).exists_isMinOn
      (by simpa [Set.Nonempty] using hne) (f := fun y => ⟪y, T y⟫_ℝ) (by fun_prop)
    have hu0n : u0 ≠ 0 := by
      rintro rfl
      simp at hu0
    refine ⟨_, hpos u0 hu0n, fun y => ?_⟩
    by_cases hy : y = 0
    · simp [hy]
    · have hy' : ‖y‖ ≠ 0 := norm_ne_zero_iff.2 hy
      have hu : ‖‖y‖⁻¹ • y‖ = 1 := by
        rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hy']
      have h1 : ⟪u0, T u0⟫_ℝ ≤ ⟪‖y‖⁻¹ • y, T (‖y‖⁻¹ • y)⟫_ℝ := hmin (by simpa using hu)
      have h2 := hhom ‖y‖ (‖y‖⁻¹ • y)
      rw [smul_smul, mul_inv_cancel₀ hy', one_smul] at h2
      rw [h2]
      exact (mul_comm _ _).le.trans (mul_le_mul_of_nonneg_left h1 (sq_nonneg _))
  · refine ⟨1, one_pos, fun y => ?_⟩
    have : y = 0 := by
      by_contra hy
      exact hne ⟨‖y‖⁻¹ • y, by
        rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (norm_ne_zero_iff.2 hy)]⟩
    simp [this]

omit [DecidableEq ι] in
/-- A uniform positive lower bound survives a small operator perturbation. -/
lemma lower_of_close {A B : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι} {c : ℝ}
    (hA : ∀ y, c * ‖y‖ ^ 2 ≤ ⟪y, A y⟫_ℝ) (hAB : ‖B - A‖ < c / 2) (y : EuclideanSpace ℝ ι) :
    c / 2 * ‖y‖ ^ 2 ≤ ⟪y, B y⟫_ℝ := by
  have h1 : -(‖B - A‖ * ‖y‖ ^ 2) ≤ ⟪y, (B - A) y⟫_ℝ := by
    have h' : ‖y‖ * ‖(B - A) y‖ ≤ ‖B - A‖ * ‖y‖ ^ 2 :=
      calc ‖y‖ * ‖(B - A) y‖ ≤ ‖y‖ * (‖B - A‖ * ‖y‖) :=
            mul_le_mul_of_nonneg_left ((B - A).le_opNorm y) (norm_nonneg _)
        _ = ‖B - A‖ * ‖y‖ ^ 2 := by ring
    linarith [neg_abs_le ⟪y, (B - A) y⟫_ℝ, abs_real_inner_le_norm y ((B - A) y)]
  have h2 : ⟪y, B y⟫_ℝ = ⟪y, A y⟫_ℝ + ⟪y, (B - A) y⟫_ℝ := by
    rw [← inner_add_right]
    simp
  linarith [hA y, mul_le_mul_of_nonneg_right hAB.le (sq_nonneg ‖y‖)]

/-- Near a nondegenerate covariance: still positive definite, inverse bounded, density uniformly
    Gaussian. -/
lemma eventually_good {S : Matrix ι ι ℝ} (hS : S.PosDef) :
    ∃ c K : ℝ, 0 < c ∧ ∀ᶠ (v : EuclideanSpace ℝ (ι × ι)) in 𝓝 (covVec S),
      (covMat v).PosDef ∧ ‖invOp v‖ ≤ K ∧ ∀ y, c * ‖y‖ ^ 2 ≤ quad v y := by
  have h0 : covMat (covVec S) = S := covMat_covVec hS.isHermitian.isSymm
  have hcov0 : covOp (covVec S) = Matrix.toEuclideanCLM (n := ι) (𝕜 := ℝ) S := by
    change Matrix.toEuclideanCLM (n := ι) (𝕜 := ℝ) (covMat (covVec S)) = _
    rw [h0]
  obtain ⟨c1, hc1, hl1⟩ := exists_lower_bound hS
  have hPD : ∀ᶠ v in 𝓝 (covVec S), (covMat v).PosDef := by
    have hclose : ∀ᶠ v in 𝓝 (covVec S), ‖covOp v - covOp (covVec S)‖ < c1 / 2 :=
      (by fun_prop : Continuous fun v : EuclideanSpace ℝ (ι × ι) =>
        ‖covOp v - covOp (covVec S)‖).continuousAt.eventually_lt continuousAt_const (by simpa using half_pos hc1)
    filter_upwards [hclose] with v hv
    have hl : ∀ y, c1 / 2 * ‖y‖ ^ 2 ≤ ⟪y, covOp v y⟫_ℝ :=
      lower_of_close (hcov0 ▸ hl1) hv
    refine Matrix.PosDef.of_dotProduct_mulVec_pos
      (Matrix.isHermitian_iff_isSymm.2 (covMat_isSymm v)) fun x hx => ?_
    have hy : (WithLp.toLp 2 x : EuclideanSpace ℝ ι) ≠ 0 := by simpa using hx
    have := hl (WithLp.toLp 2 x)
    have hn : 0 < ‖(WithLp.toLp 2 x : EuclideanSpace ℝ ι)‖ := norm_pos_iff.2 hy
    change c1 / 2 * _ ≤ ⟪_, Matrix.toEuclideanCLM (n := ι) (𝕜 := ℝ) (covMat v) _⟫_ℝ at this
    rw [Matrix.inner_toEuclideanCLM] at this
    simpa using lt_of_lt_of_le (by positivity) this
  have hv0 : (covMat (covVec S)).PosDef := by
    rw [h0]
    exact hS
  obtain ⟨D, hD, -⟩ := hasFDerivAt_invOp hv0
  have hinv0 : invOp (covVec S) = Matrix.toEuclideanCLM (n := ι) (𝕜 := ℝ) S⁻¹ := by
    rw [invOp_eq hv0, h0]
  obtain ⟨c2, hc2, hl2⟩ := exists_lower_bound hS.inv
  have hclose : ∀ᶠ v in 𝓝 (covVec S), ‖invOp v - invOp (covVec S)‖ < min 1 (c2 / 2) := by
    have h := hD.continuousAt
    have : ContinuousAt (fun v => ‖invOp v - invOp (covVec S)‖) (covVec S) := by fun_prop
    exact this.eventually_lt continuousAt_const (by simpa using lt_min one_pos (half_pos hc2))
  refine ⟨c2 / 2, ‖invOp (covVec S)‖ + 1, half_pos hc2, ?_⟩
  filter_upwards [hPD, hclose] with v hv1 hv2
  refine ⟨hv1, ?_, fun y => lower_of_close (hinv0 ▸ hl2) (hv2.trans_le (min_le_right _ _)) y⟩
  linarith [norm_le_norm_add_norm_sub' (invOp v) (invOp (covVec S)),
    hv2.trans_le (min_le_left _ _)]

/-- The unnormalised Gaussian integrand at covariance parameter `v`. -/
def integrand (φ : (ι → ℝ) → ℝ) (v : EuclideanSpace ℝ (ι × ι)) (y : EuclideanSpace ℝ ι) : ℝ :=
  φ y.ofLp * Real.exp (-quad v y / 2)

/-- The gradient in `v` of `integrand φ v y`. -/
def integrandGrad (φ : (ι → ℝ) → ℝ) (v : EuclideanSpace ℝ (ι × ι)) (y : EuclideanSpace ℝ ι) :
    EuclideanSpace ℝ (ι × ι) :=
  (integrand φ v y / 2) • outerVec (invOp v y)

lemma hasFDerivAt_integrand (φ : (ι → ℝ) → ℝ) {v : EuclideanSpace ℝ (ι × ι)}
    (hv : (covMat v).PosDef) (y : EuclideanSpace ℝ ι) :
    HasFDerivAt (fun v => integrand φ v y) (innerSL ℝ (integrandGrad φ v y)) v := by
  have hq := ((hasFDerivAt_quad hv y).const_mul (-1 / 2 : ℝ)).congr_of_eventuallyEq
    (f₁ := fun v => -quad v y / 2) (Filter.Eventually.of_forall fun w => by ring)
  have h := hq.exp.const_mul (φ y.ofLp)
  refine h.congr_fderiv ?_
  ext k
  simp [integrandGrad, integrand]
  ring

omit [DecidableEq ι] in
lemma integrable_exp_neg_sq_norm {b : ℝ} (hb : 0 < b) :
    Integrable (fun y : EuclideanSpace ℝ ι => Real.exp (-b * ‖y‖ ^ 2)) := by
  have h := (GaussianFourier.integrable_cexp_neg_mul_sq_norm_add_of_euclideanSpace (ι := ι)
    (b := (b : ℂ)) (by simpa using hb) 0 0).norm
  convert h using 2 with y
  rw [Complex.norm_exp]
  simp [← Complex.ofReal_pow]

/-- A polynomial is dominated by a Gaussian of half the rate. -/
lemma pow_mul_exp_le {b : ℝ} (hb : 0 < b) (k : ℕ) :
    ∃ K : ℝ, ∀ s : ℝ, 0 ≤ s → s ^ k * Real.exp (-b * s ^ 2) ≤ K * Real.exp (-(b / 2) * s ^ 2) := by
  refine ⟨max 1 (k.factorial * (2 / b) ^ k), fun s hs => ?_⟩
  have he : Real.exp (-b * s ^ 2) = Real.exp (-(b / 2) * s ^ 2) * Real.exp (-(b / 2) * s ^ 2) := by
    rw [← Real.exp_add]
    ring_nf
  rw [he, ← mul_assoc]
  refine mul_le_mul_of_nonneg_right ?_ (Real.exp_pos _).le
  rcases le_total s 1 with h | h
  · calc s ^ k * Real.exp (-(b / 2) * s ^ 2) ≤ 1 * 1 := by
          refine mul_le_mul (pow_le_one₀ hs h) ?_ (Real.exp_pos _).le zero_le_one
          rw [Real.exp_le_one_iff]
          nlinarith [sq_nonneg s]
      _ ≤ _ := by simp
  · have h1 : s ^ k ≤ (s ^ 2) ^ k := by
      rw [← pow_mul]
      exact pow_le_pow_right₀ h (by omega)
    have h2 := Real.pow_div_factorial_le_exp (b / 2 * s ^ 2) (by positivity) k
    rw [div_le_iff₀ (by positivity), mul_pow] at h2
    have hbk : (2 / b) ^ k * (b / 2) ^ k = 1 := by
      rw [← mul_pow, show 2 / b * (b / 2) = 1 by field_simp, one_pow]
    have h3 : (s ^ 2) ^ k ≤ k.factorial * (2 / b) ^ k * Real.exp (b / 2 * s ^ 2) :=
      calc (s ^ 2) ^ k = (2 / b) ^ k * ((b / 2) ^ k * (s ^ 2) ^ k) := by
            rw [← mul_assoc, hbk, one_mul]
        _ ≤ (2 / b) ^ k * (Real.exp (b / 2 * s ^ 2) * k.factorial) := by gcongr
        _ = _ := by ring
    calc s ^ k * Real.exp (-(b / 2) * s ^ 2) ≤ (s ^ 2) ^ k * Real.exp (-(b / 2) * s ^ 2) :=
          mul_le_mul_of_nonneg_right h1 (Real.exp_pos _).le
      _ ≤ (k.factorial * (2 / b) ^ k * Real.exp (b / 2 * s ^ 2)) * Real.exp (-(b / 2) * s ^ 2) :=
          mul_le_mul_of_nonneg_right h3 (Real.exp_pos _).le
      _ = k.factorial * (2 / b) ^ k := by
          rw [mul_assoc, ← Real.exp_add]
          simp
      _ ≤ _ := le_max_right _ _

omit [DecidableEq ι] in
/-- Polynomial times Gaussian is integrable. -/
lemma integrable_pow_mul_exp {b : ℝ} (hb : 0 < b) (k : ℕ) :
    Integrable (fun y : EuclideanSpace ℝ ι => ‖y‖ ^ k * Real.exp (-b * ‖y‖ ^ 2)) := by
  obtain ⟨K, hK⟩ := pow_mul_exp_le hb k
  refine ((integrable_exp_neg_sq_norm (ι := ι) (half_pos hb)).const_mul K).mono'
    (by fun_prop) (Filter.Eventually.of_forall fun y => ?_)
  rw [Real.norm_of_nonneg (by positivity)]
  exact hK _ (norm_nonneg _)

/-- A polynomial bound on any value forces a nonnegative constant. -/
lemma nonneg_of_growth {f C m : ℝ} (hm : 0 ≤ m) (h : |f| ≤ C * (1 + m)) : 0 ≤ C :=
  nonneg_of_mul_nonneg_left ((abs_nonneg _).trans h) (by linarith)

omit [DecidableEq ι] in
lemma norm_ofLp_le (y : EuclideanSpace ℝ ι) : ‖y.ofLp‖ ≤ ‖y‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg y)).2 fun i => PiLp.norm_apply_le y i

lemma abs_integrand_le {φ : (ι → ℝ) → ℝ} {C : ℝ} {p : ℕ} (hφ : ∀ u, |φ u| ≤ C * (1 + ‖u‖ ^ p))
    {v : EuclideanSpace ℝ (ι × ι)} {c : ℝ} (hq : ∀ y, c * ‖y‖ ^ 2 ≤ quad v y)
    (y : EuclideanSpace ℝ ι) :
    |integrand φ v y| ≤
      C * (Real.exp (-(c / 2) * ‖y‖ ^ 2) + ‖y‖ ^ p * Real.exp (-(c / 2) * ‖y‖ ^ 2)) := by
  have hC : 0 ≤ C := nonneg_of_growth (by positivity) (hφ 0)
  have h1 : |φ y.ofLp| ≤ C * (1 + ‖y‖ ^ p) :=
    (hφ _).trans (mul_le_mul_of_nonneg_left
      (add_le_add_right (pow_le_pow_left₀ (norm_nonneg _) (norm_ofLp_le y) p) 1) hC)
  have h2 : Real.exp (-quad v y / 2) ≤ Real.exp (-(c / 2) * ‖y‖ ^ 2) := by
    apply Real.exp_le_exp.2
    linarith [hq y]
  rw [integrand, abs_mul, abs_of_pos (Real.exp_pos _)]
  calc |φ y.ofLp| * Real.exp (-quad v y / 2)
      ≤ C * (1 + ‖y‖ ^ p) * Real.exp (-(c / 2) * ‖y‖ ^ 2) :=
        mul_le_mul h1 h2 (Real.exp_pos _).le (by positivity)
    _ = _ := by ring

/-- Integrable envelope of `‖integrandGrad φ v ·‖` near the base point. -/
def gradBound (C K c : ℝ) (p : ℕ) (y : EuclideanSpace ℝ ι) : ℝ :=
  C * K ^ 2 / 2 * (‖y‖ ^ 2 * Real.exp (-(c / 2) * ‖y‖ ^ 2) +
    ‖y‖ ^ (p + 2) * Real.exp (-(c / 2) * ‖y‖ ^ 2))

omit [DecidableEq ι] in
lemma integrable_gradBound (C K : ℝ) {c : ℝ} (hc : 0 < c) (p : ℕ) :
    Integrable (gradBound (ι := ι) C K c p) :=
  ((integrable_pow_mul_exp (half_pos hc) 2).add
    (integrable_pow_mul_exp (half_pos hc) (p + 2))).const_mul _

lemma norm_integrandGrad_le {φ : (ι → ℝ) → ℝ} {C : ℝ} {p : ℕ}
    (hφ : ∀ u, |φ u| ≤ C * (1 + ‖u‖ ^ p)) {v : EuclideanSpace ℝ (ι × ι)} {c K : ℝ}
    (hK : ‖invOp v‖ ≤ K) (hq : ∀ y, c * ‖y‖ ^ 2 ≤ quad v y) (y : EuclideanSpace ℝ ι) :
    ‖integrandGrad φ v y‖ ≤ gradBound C K c p y := by
  have hC : 0 ≤ C := nonneg_of_growth (by positivity) (hφ 0)
  have hw : ‖invOp v y‖ ≤ K * ‖y‖ := ((invOp v).le_opNorm y).trans (by gcongr)
  have hw2 : ‖invOp v y‖ ^ 2 ≤ (K * ‖y‖) ^ 2 := by gcongr
  have hi := abs_integrand_le hφ hq y
  rw [gradBound, integrandGrad, norm_smul, norm_outerVec, Real.norm_eq_abs, abs_div, abs_two]
  calc |integrand φ v y| / 2 * ‖invOp v y‖ ^ 2
      ≤ (C * (Real.exp (-(c / 2) * ‖y‖ ^ 2) + ‖y‖ ^ p * Real.exp (-(c / 2) * ‖y‖ ^ 2))) / 2 *
        (K * ‖y‖) ^ 2 := by gcongr
    _ = _ := by ring

omit [Fintype ι] [DecidableEq ι] in
lemma continuous_outerVec : Continuous (outerVec : EuclideanSpace ℝ ι → EuclideanSpace ℝ (ι × ι)) := by
  unfold outerVec
  fun_prop

lemma aestronglyMeasurable_integrand {φ : (ι → ℝ) → ℝ} (hφm : Measurable φ)
    (v : EuclideanSpace ℝ (ι × ι)) : AEStronglyMeasurable (integrand φ v) volume := by
  refine (hφm.comp (PiLp.continuous_ofLp 2 _).measurable).aestronglyMeasurable.mul ?_
  unfold quad
  fun_prop

lemma aestronglyMeasurable_integrandGrad {φ : (ι → ℝ) → ℝ} (hφm : Measurable φ)
    (v : EuclideanSpace ℝ (ι × ι)) : AEStronglyMeasurable (integrandGrad φ v) volume := by
  have h : AEStronglyMeasurable (fun y => integrand φ v y / 2) volume := by
    simp only [div_eq_mul_inv]
    exact (aestronglyMeasurable_integrand hφm v).mul_const _
  refine h.smul ?_
  exact (continuous_outerVec.comp (invOp v).continuous).aestronglyMeasurable

lemma integrable_integrandGrad {φ : (ι → ℝ) → ℝ} (hφm : Measurable φ) {C : ℝ} {p : ℕ}
    (hφ : ∀ u, |φ u| ≤ C * (1 + ‖u‖ ^ p)) {v : EuclideanSpace ℝ (ι × ι)} {c K : ℝ} (hc : 0 < c)
    (hK : ‖invOp v‖ ≤ K) (hq : ∀ y, c * ‖y‖ ^ 2 ≤ quad v y) :
    Integrable (integrandGrad φ v) :=
  (integrable_gradBound C K hc p).mono' (aestronglyMeasurable_integrandGrad hφm v)
    (Filter.Eventually.of_forall (norm_integrandGrad_le hφ hK hq))

/-- Differentiation under the integral sign for the unnormalised Gaussian mass. -/
lemma hasFDerivAt_integral_integrand {φ : (ι → ℝ) → ℝ} (hφm : Measurable φ) {C : ℝ} {p : ℕ}
    (hφ : ∀ u, |φ u| ≤ C * (1 + ‖u‖ ^ p)) {S : Matrix ι ι ℝ} (hS : S.PosDef) :
    HasFDerivAt (fun v => ∫ y, integrand φ v y)
      (innerSL ℝ (∫ y, integrandGrad φ (covVec S) y)) (covVec S) := by
  obtain ⟨c, K, hc, hgood⟩ := eventually_good hS
  obtain ⟨hPD0, hK0, hq0⟩ := hgood.self_of_nhds
  have hb := integrable_gradBound (ι := ι) C K hc p
  have hgint := integrable_integrandGrad hφm hφ hc hK0 hq0
  have hFint : Integrable (integrand φ (covVec S)) := by
    have h0 := integrable_pow_mul_exp (ι := ι) (half_pos hc) 0
    have hp := integrable_pow_mul_exp (ι := ι) (half_pos hc) p
    refine ((h0.add hp).const_mul C).mono' (aestronglyMeasurable_integrand hφm _)
      (Eventually.of_forall fun y => ?_)
    simpa using abs_integrand_le hφ hq0 y
  have h := hasFDerivAt_integral_of_dominated_of_fderiv_le (F := integrand φ)
    (F' := fun v y => innerSL ℝ (integrandGrad φ v y)) (x₀ := covVec S)
    (s := {v | (covMat v).PosDef ∧ ‖invOp v‖ ≤ K ∧ ∀ y, c * ‖y‖ ^ 2 ≤ quad v y}) hgood
    (Eventually.of_forall (aestronglyMeasurable_integrand hφm)) hFint
    ((innerSL ℝ).continuous.comp_aestronglyMeasurable (aestronglyMeasurable_integrandGrad hφm _))
    (Eventually.of_forall fun y v hv => by
      rw [innerSL_apply_norm]
      exact norm_integrandGrad_le hφ hv.2.1 hv.2.2 y)
    hb (Eventually.of_forall fun y v hv => hasFDerivAt_integrand φ hv.1 y)
  rwa [← ContinuousLinearMap.integral_comp_comm (innerSL ℝ) hgint]

lemma quad_eq {v : EuclideanSpace ℝ (ι × ι)} (hv : (covMat v).PosDef) (y : EuclideanSpace ℝ ι) :
    quad v y = y.ofLp ⬝ᵥ ((covMat v)⁻¹ *ᵥ y.ofLp) := by
  rw [quad, invOp_eq hv, Matrix.inner_toEuclideanCLM]

lemma integrand_eq {v : EuclideanSpace ℝ (ι × ι)} (hv : (covMat v).PosDef)
    (φ : (ι → ℝ) → ℝ) (y : EuclideanSpace ℝ ι) :
    integrand φ v y = φ y.ofLp * gaussExp (covMat v) y := by
  rw [integrand, gaussExp, quad_eq hv]

/-- Components of the integrated gradient are weighted second moments of `S⁻¹ y`. -/
lemma integral_integrandGrad_apply {φ : (ι → ℝ) → ℝ} (hφm : Measurable φ) {C : ℝ} {p : ℕ}
    (hφ : ∀ u, |φ u| ≤ C * (1 + ‖u‖ ^ p)) {S : Matrix ι ι ℝ} (hS : S.PosDef) (ab : ι × ι) :
    (∫ y, integrandGrad φ (covVec S) y) ab =
      (∫ y, φ y.ofLp * ((S⁻¹ *ᵥ y.ofLp) ab.1 * (S⁻¹ *ᵥ y.ofLp) ab.2) * gaussExp S y) / 2 := by
  obtain ⟨c, K, hc, hgood⟩ := eventually_good hS
  obtain ⟨hPD0, hK0, hq0⟩ := hgood.self_of_nhds
  have h0 : covMat (covVec S) = S := covMat_covVec hS.isHermitian.isSymm
  have hint := integrable_integrandGrad hφm hφ hc hK0 hq0
  have h := ContinuousLinearMap.integral_comp_comm (EuclideanSpace.proj (𝕜 := ℝ) ab) hint
  change (EuclideanSpace.proj (𝕜 := ℝ) ab) (∫ y, integrandGrad φ (covVec S) y) = _
  rw [← h, ← integral_div]
  refine integral_congr_ae (Filter.Eventually.of_forall fun y => ?_)
  simp only [EuclideanSpace.coe_proj, integrandGrad, integrand_eq hPD0, h0, outerVec,
    invOp_apply hPD0, PiLp.smul_apply, smul_eq_mul]
  ring

/-- E ψ(X) for X ~ N(0, S). -/
def gaussMean (ψ : (ι → ℝ) → ℝ) (S : Matrix ι ι ℝ) : ℝ :=
  ∫ y, ψ y.ofLp ∂multivariateGaussian 0 S

/-- The gradient of S ↦ E ψ(X) over index pairs: ½ Cov(ψ(X), (S⁻¹X)_a (S⁻¹X)_b), X ~ N(0, S). -/
def gaussCovGrad (ψ : (ι → ℝ) → ℝ) (S : Matrix ι ι ℝ) : EuclideanSpace ℝ (ι × ι) :=
  WithLp.toLp 2 fun ab =>
    ((∫ y, ψ y.ofLp * ((S⁻¹ *ᵥ y.ofLp) ab.1 * (S⁻¹ *ᵥ y.ofLp) ab.2) ∂multivariateGaussian 0 S) -
      gaussMean ψ S * ∫ y, (S⁻¹ *ᵥ y.ofLp) ab.1 * (S⁻¹ *ᵥ y.ofLp) ab.2 ∂multivariateGaussian 0 S) / 2

/-- Differentiability of a Gaussian mean in its (symmetrised) covariance, at a nondegenerate one. The
    test need only be measurable with polynomial growth. -/
theorem gaussMean_hasGradientAt {ψ : (ι → ℝ) → ℝ} (hψm : Measurable ψ) {C : ℝ} {p : ℕ}
    (hψ : ∀ u, |ψ u| ≤ C * (1 + ‖u‖ ^ p)) {S : Matrix ι ι ℝ} (hS : S.PosDef) :
    HasGradientAt (fun v => gaussMean ψ (covMat v)) (gaussCovGrad ψ S) (covVec S) := by
  have h0 : covMat (covVec S) = S := covMat_covVec hS.isHermitian.isSymm
  have hone : ∀ u : ι → ℝ, |(fun _ => (1 : ℝ)) u| ≤ 1 * (1 + ‖u‖ ^ 0) := fun u => by simp
  have hN := hasFDerivAt_integral_integrand hψm hψ hS
  have hZ := hasFDerivAt_integral_integrand (measurable_const (a := (1 : ℝ))) hone hS
  have hPD0 : (covMat (covVec S)).PosDef := by
    rw [h0]
    exact hS
  have hZ0 : 0 < ∫ y, integrand (fun _ => (1 : ℝ)) (covVec S) y := by
    simp_rw [integrand_eq hPD0, h0, one_mul]
    exact gaussNorm_pos hS
  have hinv := (hasDerivAt_inv hZ0.ne').comp_hasFDerivAt (covVec S) hZ
  have h := hN.mul hinv
  have hN0 : ∫ y, integrand ψ (covVec S) y = ∫ y, ψ y.ofLp * gaussExp S y := by
    simp_rw [integrand_eq hPD0, h0]
  have hZ0' : ∫ y, integrand (fun _ => (1 : ℝ)) (covVec S) y = gaussNorm S := by
    simp_rw [integrand_eq hPD0, h0, one_mul]
    rfl
  have hG : gaussCovGrad ψ S =
      (gaussNorm S)⁻¹ • (∫ y, integrandGrad ψ (covVec S) y) -
        ((∫ y, ψ y.ofLp * gaussExp S y) * (gaussNorm S ^ 2)⁻¹) •
          (∫ y, integrandGrad (fun _ => (1 : ℝ)) (covVec S) y) := by
    ext ab
    simp only [PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul, integral_integrandGrad_apply hψm hψ hS,
      integral_integrandGrad_apply (measurable_const (a := (1 : ℝ))) hone hS, gaussCovGrad, gaussMean,
      integral_multivariateGaussian_eq hS]
    have hZn := (gaussNorm_pos hS).ne'
    simp only [one_mul]
    field_simp
  obtain ⟨c, K, hc, hgood⟩ := eventually_good hS
  rw [hasGradientAt_iff_hasFDerivAt]
  refine (h.congr_of_eventuallyEq ?_).congr_fderiv ?_
  · filter_upwards [hgood] with v hv
    simp only [Pi.mul_apply, Function.comp_apply, gaussMean, integral_multivariateGaussian_eq hv.1,
      integrand_eq hv.1, gaussNorm]
    simp [div_eq_mul_inv]
  · ext k
    rw [hG]
    simp only [Function.comp_apply, hN0, hZ0', InnerProductSpace.toDual_apply_apply,
      inner_sub_left, inner_smul_left]
    simp
    ring

#print axioms covMat_covVec
#print axioms continuous_covMat
#print axioms gaussMean_hasGradientAt

end TensorEngine.CLT
