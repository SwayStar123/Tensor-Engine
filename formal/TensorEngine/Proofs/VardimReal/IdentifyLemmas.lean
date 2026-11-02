import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.Analysis.InnerProductSpace.Projection.Reflection
import Mathlib.Analysis.InnerProductSpace.Positive
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.MeasureTheory.Function.LpSeminorm.Prod
import Mathlib.Tactic

/-! Analytic estimates for identifying the engine's real-ratio CDC limit with its Gaussian recursion. -/

noncomputable section

open MeasureTheory ProbabilityTheory
open scoped RealInnerProductSpace NNReal ENNReal

namespace TensorEngine.VardimReal.Identify

variable {E H : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- Normal equations control fitted values without controlling the change in coefficients. -/
private theorem normalEquations_estimate (Y₁ Y₀ : E →L[ℝ] H) (C₁ C₀ : E →L[ℝ] E)
    (d₁ d₀ a₁ a₀ : E) (M : ℝ) (hM : 0 ≤ M)
    (hGram : ∀ x, ‖Y₀ x‖ ^ 2 = ⟪x, C₀ x⟫)
    (h₁ : C₁ a₁ = d₁) (h₀ : C₀ a₀ = d₀) (ha₁ : ‖a₁‖ ≤ M) (ha₀ : ‖a₀‖ ≤ M) :
    ‖Y₁ a₁ - Y₀ a₀‖ ≤ M * ‖Y₁ - Y₀‖ +
      Real.sqrt (2 * M * (M * ‖C₁ - C₀‖ + ‖d₁ - d₀‖)) := by
  have ha : ‖a₁ - a₀‖ ≤ 2 * M := (norm_sub_le _ _).trans (by linarith)
  have heq : C₀ (a₁ - a₀) = (C₀ - C₁) a₁ + (d₁ - d₀) := by
    simp only [map_sub, sub_apply, h₁, h₀]
    abel
  have hc : ‖C₀ (a₁ - a₀)‖ ≤ M * ‖C₁ - C₀‖ + ‖d₁ - d₀‖ := by
    rw [heq]
    calc
      _ ≤ ‖(C₀ - C₁) a₁‖ + ‖d₁ - d₀‖ := norm_add_le _ _
      _ ≤ ‖C₀ - C₁‖ * ‖a₁‖ + ‖d₁ - d₀‖ := by
        gcongr
        exact (C₀ - C₁).le_opNorm _
      _ ≤ M * ‖C₁ - C₀‖ + ‖d₁ - d₀‖ := by
        rw [norm_sub_rev C₀]
        nlinarith [norm_nonneg (C₁ - C₀)]
  have hs : ‖Y₀ (a₁ - a₀)‖ ≤ Real.sqrt (2 * M * (M * ‖C₁ - C₀‖ + ‖d₁ - d₀‖)) := by
    apply Real.le_sqrt_of_sq_le
    rw [hGram]
    exact (real_inner_le_norm _ _).trans (mul_le_mul ha hc (norm_nonneg _) (by positivity))
  calc
    _ = ‖(Y₁ - Y₀) a₁ + Y₀ (a₁ - a₀)‖ := by simp
    _ ≤ ‖(Y₁ - Y₀) a₁‖ + ‖Y₀ (a₁ - a₀)‖ := norm_add_le _ _
    _ ≤ M * ‖Y₁ - Y₀‖ +
        Real.sqrt (2 * M * (M * ‖C₁ - C₀‖ + ‖d₁ - d₀‖)) := by
      gcongr
      calc
        _ ≤ ‖Y₁ - Y₀‖ * ‖a₁‖ := (Y₁ - Y₀).le_opNorm _
        _ ≤ M * ‖Y₁ - Y₀‖ := by nlinarith [norm_nonneg (Y₁ - Y₀)]

private lemma bounded_range_solution [FiniteDimensional ℝ E] (S : E →ₗ[ℝ] E)
    (hS : S.IsSymmetric) (b : E) (L : ℝ) (hL : 0 ≤ L)
    (hb : ∀ w, |⟪w, b⟫| ≤ L * ‖S w‖) :
    ∃ c ∈ S.range, S c = b ∧ ‖c‖ ≤ L := by
  have hr : S.kerᗮ = S.range := by rw [S.orthogonal_ker, hS.adjoint_eq]
  have hbr : b ∈ S.range := by
    rw [← hr, Submodule.mem_orthogonal']
    intro w hw
    have h := hb w
    rw [LinearMap.mem_ker.mp hw, norm_zero, mul_zero] at h
    simpa only [real_inner_comm] using abs_nonpos_iff.mp h
  obtain ⟨x, hx⟩ := hbr
  obtain ⟨z, hz, c, hc, hxc⟩ := S.ker.exists_add_mem_mem_orthogonal x
  have hcr : c ∈ S.range := hr ▸ hc
  have hsc : S c = b := by
    rw [hxc, map_add, LinearMap.mem_ker.mp hz, zero_add] at hx
    exact hx
  refine ⟨c, hcr, hsc, ?_⟩
  obtain ⟨w, hw⟩ := hcr
  have h := hb w
  rw [← hsc, ← hS w c, hw, real_inner_self_eq_norm_sq] at h
  rw [abs_of_nonneg (sq_nonneg _)] at h
  by_cases hc0 : ‖c‖ = 0
  · simpa [hc0] using hL
  · nlinarith [norm_pos_iff.mpr (norm_ne_zero_iff.mp hc0)]

section Gaussian

variable [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]
  {U : Type*} [MeasurableSpace U] (ν : Measure U) [IsProbabilityMeasure ν]

/-- A linear image of the standard Gaussian has covariance AA* and zero mean. -/
lemma gaussian_linear_image (A : E →L[ℝ] E) :
    (∫ v, v ∂(stdGaussian E).map A) = 0 ∧
    ∀ x y, covarianceBilin ((stdGaussian E).map A) x y = ⟪x, A (A.adjoint y)⟫ := by
  refine ⟨?_, ?_⟩
  · rw [A.integral_id_map IsGaussian.integrable_id, integral_id_stdGaussian, map_zero]
  · intro x y
    rw [covarianceBilin_map IsGaussian.memLp_two_id, covarianceBilin_stdGaussian]
    change ⟪A.adjoint x, A.adjoint y⟫ = ⟪x, A (A.adjoint y)⟫
    exact A.adjoint_inner_left (A.adjoint y) x

/-- The independent auxiliary input is represented by the second factor of a product measure. -/
def gaussianCovector (A : E →L[ℝ] E) (F : E → U → ℝ) : E :=
  ∫ p : E × U, F (A p.1) p.2 • A p.1 ∂(stdGaussian E).prod ν

private lemma gaussian_inner_sq (q : E) :
    ∫ p : E × U, ⟪q, p.1⟫ ^ 2 ∂(stdGaussian E).prod ν = ‖q‖ ^ 2 := by
  have h := congrArg (fun B : E →L[ℝ] E →L[ℝ] ℝ => B q q)
    (covarianceBilin_stdGaussian (E := E))
  rw [covarianceBilin_apply IsGaussian.memLp_two_id] at h
  change (∫ z, ⟪q, z - ∫ x, id x ∂stdGaussian E⟫ *
    ⟪q, z - ∫ x, id x ∂stdGaussian E⟫ ∂stdGaussian E) = ⟪q, q⟫ at h
  rw [integral_fun_fst (fun x : E => ⟪q, x⟫ ^ 2)]
  simpa [integral_id_stdGaussian, ← pow_two, real_inner_self_eq_norm_sq,
    innerSL_apply_apply] using h

/-- Gaussian reflection gives the sharp covariance inequality, including zero-variance directions. -/
theorem gaussian_covariance_bound (A : E →L[ℝ] E) (F : E → U → ℝ) (L : ℝ≥0)
    (hLip : ∀ u, LipschitzWith L (fun v => F v u))
    (hF : MemLp (fun p : E × U => F (A p.1) p.2) 2 ((stdGaussian E).prod ν)) (w : E) :
    |⟪w, gaussianCovector ν A F⟫| ≤ L * ‖A (A.adjoint w)‖ := by
  let P := (stdGaussian E).prod ν
  have hG : MemLp (fun p : E × U => p.1) 2 P := IsGaussian.memLp_two_id.comp_fst ν
  have hV := A.comp_memLp' hG
  have hi : Integrable (fun p : E × U => F (A p.1) p.2 • A p.1) P :=
    memLp_one_iff_integrable.mp (hF.smul hV)
  rw [gaussianCovector, ← integral_inner hi]
  simp_rw [inner_smul_right, ← A.adjoint_inner_left]
  let q := A.adjoint w
  change |∫ p : E × U, F (A p.1) p.2 * ⟪q, p.1⟫ ∂P| ≤ L * ‖A q‖
  by_cases hq : q = 0
  · simp [hq]
  have hq2 : ‖q‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr hq)
  let r := (ℝ ∙ q)ᗮ.reflection
  have hr (g : E) : r g = g - (2 * (⟪q, g⟫ / ‖q‖ ^ 2)) • q := by
    simp only [r, Submodule.reflection_orthogonal_apply, Submodule.reflection_singleton_apply]
    module
  have hqr (g : E) : ⟪q, r g⟫ = -⟪q, g⟫ := by
    rw [hr, inner_sub_right, inner_smul_right, real_inner_self_eq_norm_sq]
    field_simp
    ring
  let e : E × U ≃ᵐ E × U :=
    r.toHomeomorph.toMeasurableEquiv.prodCongr (MeasurableEquiv.refl U)
  have hp : MeasurePreserving e P P :=
    (show MeasurePreserving r (stdGaussian E) (stdGaussian E) from
      ⟨r.continuous.measurable, stdGaussian_map r⟩).prod (MeasurePreserving.id ν)
  let f (p : E × U) := F (A p.1) p.2 * ⟪q, p.1⟫
  have hf : Integrable f P := hF.integrable_mul (hG.const_inner q)
  have hfe : Integrable (fun p => f (e p)) P := hp.integrable_comp_of_integrable hf
  have hid : (∫ p, f p ∂P) = (∫ p, (f p + f (e p)) ∂P) / 2 := by
    rw [integral_add hf hfe, hp.integral_comp' f]
    ring
  have hpoint (p : E × U) :
      |f p + f (e p)| ≤ (2 * L * ‖A q‖ / ‖q‖ ^ 2) * ⟪q, p.1⟫ ^ 2 := by
    have hl := (hLip p.2).norm_sub_le (A p.1) (A (r p.1))
    have hd : A p.1 - A (r p.1) = (2 * (⟪q, p.1⟫ / ‖q‖ ^ 2)) • A q := by
      rw [hr, map_sub, map_smul]
      abel
    rw [hd, norm_smul, Real.norm_eq_abs] at hl
    simp only [Real.norm_eq_abs] at hl
    rw [← mul_assoc] at hl
    have hab : |f p + f (e p)| = |F (A p.1) p.2 - F (A (r p.1)) p.2| * |⟪q, p.1⟫| := by
      change |F (A p.1) p.2 * ⟪q, p.1⟫ + F (A (r p.1)) p.2 * ⟪q, r p.1⟫| = _
      rw [hqr]
      rw [show F (A p.1) p.2 * ⟪q, p.1⟫ + F (A (r p.1)) p.2 * -⟪q, p.1⟫ =
        (F (A p.1) p.2 - F (A (r p.1)) p.2) * ⟪q, p.1⟫ by ring]
      rw [abs_mul]
    rw [hab]
    calc
      _ ≤ ((L : ℝ) * |2 * (⟪q, p.1⟫ / ‖q‖ ^ 2)| * ‖A q‖) * |⟪q, p.1⟫| := by
        exact mul_le_mul_of_nonneg_right hl (abs_nonneg _)
      _ = _ := by
        simp only [abs_mul, abs_div, abs_pow, abs_norm]
        norm_num
        field_simp
        rw [sq_abs]
        ring
  have hbound : Integrable
      (fun p : E × U => (2 * (L : ℝ) * ‖A q‖ / ‖q‖ ^ 2) * ⟪q, p.1⟫ ^ 2) P :=
    ((hG.const_inner q).integrable_sq).const_mul _
  have hiBound : |∫ p, f p + f (e p) ∂P| ≤ 2 * (L : ℝ) * ‖A q‖ := by
    calc
      _ ≤ ∫ p, |f p + f (e p)| ∂P := abs_integral_le_integral_abs
      _ ≤ ∫ p : E × U, (2 * (L : ℝ) * ‖A q‖ / ‖q‖ ^ 2) * ⟪q, p.1⟫ ^ 2 ∂P :=
        integral_mono (hf.add hfe).abs hbound hpoint
      _ = _ := by
        rw [integral_const_mul, gaussian_inner_sq ν q]
        field_simp
  change |∫ p, f p ∂P| ≤ _
  rw [hid, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  linarith

/-- The bounded representative lies in the covariance range even when the covariance is singular. -/
theorem gaussian_covariance_solution (A : E →L[ℝ] E) (F : E → U → ℝ) (L : ℝ≥0)
    (hLip : ∀ u, LipschitzWith L (fun v => F v u))
    (hF : MemLp (fun p : E × U => F (A p.1) p.2) 2 ((stdGaussian E).prod ν)) :
    ∃ c ∈ (A.comp A.adjoint).range,
      A (A.adjoint c) = gaussianCovector ν A F ∧ ‖c‖ ≤ L := by
  apply bounded_range_solution (A.comp A.adjoint).toLinearMap
  · intro x y
    simp only [ContinuousLinearMap.coe_coe, ContinuousLinearMap.comp_apply,
      ← A.adjoint_inner_left, ← A.adjoint_inner_right]
  · exact L.coe_nonneg
  · exact gaussian_covariance_bound ν A F L hLip hF

end Gaussian

private lemma opNorm_le_basis [FiniteDimensional ℝ E] {K : ℕ}
    (b : OrthonormalBasis (Fin K) ℝ E) (T : E →L[ℝ] H) :
    ‖T‖ ≤ Real.sqrt (∑ i, ‖T (b i)‖ ^ 2) := by
  apply T.opNorm_le_bound (Real.sqrt_nonneg _)
  intro x
  calc
    ‖T x‖ = ‖∑ i, ⟪b i, x⟫ • T (b i)‖ := by
      conv_lhs => rw [← b.sum_repr x]
      simp only [map_sum, map_smul, OrthonormalBasis.repr_apply_apply]
    _ ≤ ∑ i, ‖⟪b i, x⟫ • T (b i)‖ := norm_sum_le _ _
    _ = ∑ i, |⟪b i, x⟫| * ‖T (b i)‖ := by simp only [norm_smul, Real.norm_eq_abs]
    _ ≤ Real.sqrt (∑ i, |⟪b i, x⟫| ^ 2) * Real.sqrt (∑ i, ‖T (b i)‖ ^ 2) :=
      Real.sum_mul_le_sqrt_mul_sqrt _ _ _
    _ = _ := by
      simp only [sq_abs, b.sum_sq_inner_right, Real.sqrt_sq (norm_nonneg _)]
      ring

/-- In L², the basis sum is exactly the squared L² norm of the vector of history differences. -/
private theorem normalEquations_basis_estimate [FiniteDimensional ℝ E] {K : ℕ}
    (b : OrthonormalBasis (Fin K) ℝ E) (Y₁ Y₀ : E →L[ℝ] H) (C₁ C₀ : E →L[ℝ] E)
    (d₁ d₀ a₁ a₀ : E) (M : ℝ) (hM : 0 ≤ M)
    (hGram : ∀ x, ‖Y₀ x‖ ^ 2 = ⟪x, C₀ x⟫)
    (h₁ : C₁ a₁ = d₁) (h₀ : C₀ a₀ = d₀) (ha₁ : ‖a₁‖ ≤ M) (ha₀ : ‖a₀‖ ≤ M) :
    ‖Y₁ a₁ - Y₀ a₀‖ ≤ M * Real.sqrt (∑ i, ‖(Y₁ - Y₀) (b i)‖ ^ 2) +
      Real.sqrt (2 * M * (M * ‖C₁ - C₀‖ + ‖d₁ - d₀‖)) := by
  apply (normalEquations_estimate Y₁ Y₀ C₁ C₀ d₁ d₀ a₁ a₀ M hM hGram h₁ h₀ ha₁ ha₀).trans
  gcongr
  exact opNorm_le_basis b (Y₁ - Y₀)

/-- The fitted combination is a continuous linear map in its coefficient vector. -/
def fittedMap {K : ℕ} (Y : Fin K → H) : EuclideanSpace ℝ (Fin K) →L[ℝ] H :=
  ∑ i, (EuclideanSpace.proj i).smulRight (Y i)

/-- The Gram operator is formed from the actual histories; in L² its entries are E[YᵢYⱼ]. -/
def historyGram {K : ℕ} (Y : Fin K → H) :
    EuclideanSpace ℝ (Fin K) →L[ℝ] EuclideanSpace ℝ (Fin K) :=
  (Matrix.gram ℝ Y).toEuclideanLin.toContinuousLinearMap

private lemma fitted_apply {K : ℕ} (Y : Fin K → H) (a : EuclideanSpace ℝ (Fin K)) :
    fittedMap Y a = ∑ i, a i • Y i := by
  simp [fittedMap, ContinuousLinearMap.smulRight_apply]

private lemma fitted_gram {K : ℕ} (Y : Fin K → H) (a : EuclideanSpace ℝ (Fin K)) :
    ‖fittedMap Y a‖ ^ 2 = ⟪a, historyGram Y a⟫ := by
  rw [fitted_apply, ← real_inner_self_eq_norm_sq]
  change _ = ⟪a, (Matrix.gram ℝ Y).toEuclideanLin a⟫
  rw [EuclideanSpace.inner_eq_star_dotProduct, Matrix.ofLp_toLpLin, Matrix.toLin'_apply,
    dotProduct_comm, Matrix.star_dotProduct_gram_mulVec]

private lemma fitted_basis {K : ℕ} (Y : Fin K → H) (i : Fin K) :
    fittedMap Y (EuclideanSpace.basisFun (Fin K) ℝ i) = Y i := by
  rw [fitted_apply]
  simp [EuclideanSpace.basisFun_apply]

/-- The normal-equation estimate holds for Hilbert histories, including scalar random variables in L². -/
theorem normalEquations_L2 {K : ℕ} (Y₁ Y₀ : Fin K → H)
    (d₁ d₀ a₁ a₀ : EuclideanSpace ℝ (Fin K)) (M : ℝ) (hM : 0 ≤ M)
    (h₁ : historyGram Y₁ a₁ = d₁) (h₀ : historyGram Y₀ a₀ = d₀)
    (ha₁ : ‖a₁‖ ≤ M) (ha₀ : ‖a₀‖ ≤ M) :
    ‖(∑ i, a₁ i • Y₁ i) - ∑ i, a₀ i • Y₀ i‖ ≤
      M * Real.sqrt (∑ i, ‖Y₁ i - Y₀ i‖ ^ 2) +
      Real.sqrt (2 * M * (M * ‖historyGram Y₁ - historyGram Y₀‖ + ‖d₁ - d₀‖)) := by
  have h := normalEquations_basis_estimate (EuclideanSpace.basisFun (Fin K) ℝ)
    (fittedMap Y₁) (fittedMap Y₀) (historyGram Y₁) (historyGram Y₀) d₁ d₀ a₁ a₀ M hM
    (fitted_gram Y₀) h₁ h₀ ha₁ ha₀
  simp only [sub_apply, fitted_basis] at h
  simpa only [fitted_apply] using h

private lemma sum_norm_sq_basis {K : ℕ} (b c : OrthonormalBasis (Fin K) ℝ E)
    (T : E →ₗ[ℝ] E) (hT : T.IsSymmetric) :
    ∑ i, ‖T (b i)‖ ^ 2 = ∑ j, ‖T (c j)‖ ^ 2 := by
  calc
    _ = ∑ i, ∑ j, ⟪T (b i), c j⟫ ^ 2 := by simp_rw [c.sum_sq_inner_left]
    _ = ∑ j, ∑ i, ⟪b i, T (c j)⟫ ^ 2 := by
      rw [Finset.sum_comm]
      congr 1
      ext j
      congr 1
      ext i
      rw [hT (b i) (c j)]
    _ = _ := by simp_rw [b.sum_sq_inner_right]

private lemma positive_roots_estimate [FiniteDimensional ℝ E] {K : ℕ}
    (b : OrthonormalBasis (Fin K) ℝ E) (P Q : E →ₗ[ℝ] E)
    (hP : P.IsPositive) (hQ : Q.IsPositive) :
    ∑ i, ‖(P - Q) (b i)‖ ^ 2 ≤ Real.sqrt K * Real.sqrt (∑ i, ‖(P * P - Q * Q) (b i)‖ ^ 2) := by
  have hn : Module.finrank ℝ E = K := by simpa using Module.finrank_eq_card_basis b.toBasis
  let u := hP.isSymmetric.eigenvectorBasis hn
  let v := hQ.isSymmetric.eigenvectorBasis hn
  let p := hP.isSymmetric.eigenvalues hn
  let q := hQ.isSymmetric.eigenvalues hn
  have hp (i) : 0 ≤ p i := hP.nonneg_eigenvalues hn i
  have hq (j) : 0 ≤ q j := hQ.nonneg_eigenvalues hn j
  have hPu (i) : P (u i) = p i • u i := hP.isSymmetric.apply_eigenvectorBasis hn i
  have hQv (j) : Q (v j) = q j • v j := hQ.isSymmetric.apply_eigenvectorBasis hn j
  have hD : (P - Q).IsSymmetric := hP.isSymmetric.sub hQ.isSymmetric
  have hD₂ : (P * P - Q * Q).IsSymmetric :=
    (hP.isSymmetric.pow 2).sub (hQ.isSymmetric.pow 2)
  have hentry (i j) : ⟪u i, (P - Q) (v j)⟫ = (p i - q j) * ⟪u i, v j⟫ := by
    rw [LinearMap.sub_apply, inner_sub_right, ← hP.isSymmetric (u i) (v j), hPu, hQv]
    simp only [real_inner_smul_left, real_inner_smul_right]
    ring
  have hentry₂ (i j) : ⟪u i, (P * P - Q * Q) (v j)⟫ =
      (p i ^ 2 - q j ^ 2) * ⟪u i, v j⟫ := by
    simp only [LinearMap.sub_apply, Module.End.mul_apply, inner_sub_right]
    rw [← hP.isSymmetric (u i) (P (v j)), hPu]
    simp only [real_inner_smul_left]
    rw [← hP.isSymmetric (u i) (v j), hPu, hQv, map_smul, hQv]
    simp only [real_inner_smul_left, real_inner_smul_right]
    ring
  have hsum (T : E →ₗ[ℝ] E) (hT : T.IsSymmetric) :
      ∑ i, ‖T (b i)‖ ^ 2 = ∑ z : Fin K × Fin K, ⟪u z.1, T (v z.2)⟫ ^ 2 := by
    rw [sum_norm_sq_basis b v T hT, Fintype.sum_prod_type, Finset.sum_comm]
    simp_rw [u.sum_sq_inner_right]
  rw [hsum _ hD, hsum _ hD₂]
  simp_rw [hentry, hentry₂]
  have hw : ∑ z : Fin K × Fin K, ⟪u z.1, v z.2⟫ ^ 2 = K := by
    rw [Fintype.sum_prod_type]
    simp_rw [v.sum_sq_inner_left, u.orthonormal.norm_eq_one]
    simp
  calc
    _ ≤ ∑ z : Fin K × Fin K, |⟪u z.1, v z.2⟫| *
        |(p z.1 ^ 2 - q z.2 ^ 2) * ⟪u z.1, v z.2⟫| := by
      apply Finset.sum_le_sum
      intro z _
      have hs : (p z.1 - q z.2) ^ 2 ≤ |p z.1 ^ 2 - q z.2 ^ 2| := by
        rcases le_total (p z.1) (q z.2) with h | h
        · rw [abs_of_nonpos (by nlinarith [hp z.1, hq z.2])]
          nlinarith [hp z.1, hq z.2]
        · rw [abs_of_nonneg (by nlinarith [hp z.1, hq z.2])]
          nlinarith [hp z.1, hq z.2]
      rw [abs_mul]
      nlinarith [mul_le_mul_of_nonneg_right hs (sq_nonneg ⟪u z.1, v z.2⟫),
        sq_abs ⟪u z.1, v z.2⟫]
    _ ≤ Real.sqrt (∑ z : Fin K × Fin K, |⟪u z.1, v z.2⟫| ^ 2) *
        Real.sqrt (∑ z : Fin K × Fin K,
          |(p z.1 ^ 2 - q z.2 ^ 2) * ⟪u z.1, v z.2⟫| ^ 2) :=
      Real.sum_mul_le_sqrt_mul_sqrt _ _ _
    _ = _ := by simp_rw [sq_abs, hw]

/-- The Euclidean norm of all entries is the Frobenius matrix norm. -/
def frobeniusNorm {K : ℕ} (A : Matrix (Fin K) (Fin K) ℝ) : ℝ :=
  Real.sqrt (∑ i, ∑ j, A i j ^ 2)

private lemma frobenius_sq_basis {K : ℕ} (A : Matrix (Fin K) (Fin K) ℝ) :
    frobeniusNorm A ^ 2 =
      ∑ i, ‖A.toEuclideanLin (EuclideanSpace.basisFun (Fin K) ℝ i)‖ ^ 2 := by
  rw [frobeniusNorm, Real.sq_sqrt (by positivity), Finset.sum_comm]
  congr 1
  ext i
  rw [EuclideanSpace.real_norm_sq_eq]
  congr 1
  ext j
  simp [Matrix.toEuclideanLin, Matrix.toLpLin_apply, EuclideanSpace.basisFun_apply]

open scoped MatrixOrder Matrix.Norms.L2Operator in
/-- The square-root coupling is Hölder continuous through rank changes; K is the matrix dimension. -/
theorem psd_sqrt_coupling {K : ℕ} (A B : Matrix (Fin K) (Fin K) ℝ)
    (hA : A.PosSemidef) (hB : B.PosSemidef) :
    frobeniusNorm (CFC.sqrt A - CFC.sqrt B) ^ 2 ≤
      Real.sqrt K * frobeniusNorm (A - B) := by
  have hP : (CFC.sqrt A).toEuclideanLin.IsPositive :=
    Matrix.isPositive_toEuclideanLin_iff.mpr (Matrix.nonneg_iff_posSemidef.mp (CFC.sqrt_nonneg A))
  have hQ : (CFC.sqrt B).toEuclideanLin.IsPositive :=
    Matrix.isPositive_toEuclideanLin_iff.mpr (Matrix.nonneg_iff_posSemidef.mp (CFC.sqrt_nonneg B))
  have h := positive_roots_estimate (EuclideanSpace.basisFun (Fin K) ℝ)
    (CFC.sqrt A).toEuclideanLin (CFC.sqrt B).toEuclideanLin hP hQ
  have hsA : CFC.sqrt A * CFC.sqrt A = A := by
    simpa only [pow_two] using CFC.sq_sqrt A hA.nonneg
  have hsB : CFC.sqrt B * CFC.sqrt B = B := by
    simpa only [pow_two] using CFC.sq_sqrt B hB.nonneg
  rw [frobenius_sq_basis]
  have hmul (X : Matrix (Fin K) (Fin K) ℝ) :
      X.toEuclideanLin * X.toEuclideanLin = (X * X).toEuclideanLin := by
    exact (Matrix.toLpLin_mul_same 2 X X).symm
  rw [hmul, hmul, hsA, hsB, ← map_sub, ← map_sub] at h
  rw [← frobenius_sq_basis (A - B),
    Real.sqrt_sq (show 0 ≤ frobeniusNorm (A - B) from Real.sqrt_nonneg _)] at h
  simpa only [← frobenius_sq_basis] using h

section Witnesses

abbrev Plane := EuclideanSpace ℝ (Fin 2)

def e₀ : Plane := EuclideanSpace.basisFun (Fin 2) ℝ 0
def e₁ : Plane := EuclideanSpace.basisFun (Fin 2) ℝ 1
def singularMap : Plane →L[ℝ] Plane := InnerProductSpace.rankOne ℝ e₀ e₀
def nonlinearTest (v : Plane) (_ : Unit) : ℝ := ⟪e₀, v⟫ + |⟪e₀, v⟫|

private lemma norm_e₀ : ‖e₀‖ = 1 := (EuclideanSpace.basisFun (Fin 2) ℝ).orthonormal.norm_eq_one 0
private lemma norm_e₁ : ‖e₁‖ = 1 := (EuclideanSpace.basisFun (Fin 2) ℝ).orthonormal.norm_eq_one 1

private lemma inner_e₀ : ⟪e₀, e₀⟫ = 1 := by
  rw [real_inner_self_eq_norm_sq, norm_e₀]
  norm_num

private lemma singular_apply (g : Plane) : singularMap g = ⟪e₀, g⟫ • e₀ := rfl

private lemma test_lipschitz : ∀ u, LipschitzWith 2 (fun v => nonlinearTest v u) := by
  intro u
  have h : LipschitzWith 1 (fun v : Plane => ⟪e₀, v⟫) := by
    apply LipschitzWith.of_dist_le_mul
    intro x y
    simpa only [dist_eq_norm, ← inner_sub_right, norm_e₀, one_mul, NNReal.coe_one] using
      norm_inner_le_norm e₀ (x - y)
  have habs : LipschitzWith 1 (fun v : Plane => |⟪e₀, v⟫|) := by
    simpa only [one_mul, Function.comp_def, Real.norm_eq_abs] using lipschitzWith_one_norm.comp h
  exact (h.add habs).weaken (by norm_num)

private lemma test_memLp : MemLp (fun p : Plane × Unit => nonlinearTest (singularMap p.1) p.2)
    2 ((stdGaussian Plane).prod (Measure.dirac ())) := by
  have hG : MemLp (fun p : Plane × Unit => p.1) 2
      ((stdGaussian Plane).prod (Measure.dirac ())) := IsGaussian.memLp_two_id.comp_fst _
  have ht : MemLp (fun p : Plane × Unit => ⟪e₀, singularMap p.1⟫) 2
      ((stdGaussian Plane).prod (Measure.dirac ())) := (singularMap.comp_memLp' hG).const_inner e₀
  simpa only [nonlinearTest, Real.norm_eq_abs, Pi.add_def] using ht.add ht.norm

private lemma singular_covector : gaussianCovector (Measure.dirac ()) singularMap nonlinearTest = e₀ := by
  let μ := stdGaussian Plane
  let t (g : Plane) := ⟪e₀, g⟫
  have ht : MemLp t 2 μ := IsGaussian.memLp_two_id.const_inner e₀
  have hodd : ∫ g, |t g| * t g ∂μ = 0 := by
    let r := LinearIsometryEquiv.neg ℝ (E := Plane)
    have hp : MeasurePreserving r μ μ := ⟨r.continuous.measurable, stdGaussian_map r⟩
    have h := hp.integral_comp r.toHomeomorph.measurableEmbedding (fun g => |t g| * t g)
    change (∫ x, |⟪e₀, -x⟫| * ⟪e₀, -x⟫ ∂μ) = (∫ y, |t y| * t y ∂μ) at h
    simp only [inner_neg_right, abs_neg, mul_neg, integral_neg] at h
    change -(∫ x, |t x| * t x ∂μ) = (∫ y, |t y| * t y ∂μ) at h
    linarith
  have hs : ∫ g, t g ^ 2 ∂μ = 1 := by
    have h := gaussian_inner_sq (Measure.dirac ()) e₀
    rw [integral_fun_fst (fun g : Plane => ⟪e₀, g⟫ ^ 2)] at h
    simpa [norm_e₀, μ, t] using h
  rw [gaussianCovector]
  have heq (p : Plane × Unit) : nonlinearTest (singularMap p.1) p.2 • singularMap p.1 =
      ((t p.1) ^ 2 + |t p.1| * t p.1) • e₀ := by
    simp only [nonlinearTest, singular_apply, inner_smul_right, inner_e₀, mul_one, smul_smul, t]
    congr 1
    ring
  simp_rw [heq]
  rw [integral_smul_const, integral_fun_fst (fun g : Plane => t g ^ 2 + |t g| * t g)]
  simp only [Measure.real, Measure.dirac_apply_of_mem (Set.mem_univ ()), ENNReal.toReal_one, one_smul]
  have ho : Integrable (fun g => |t g| * t g) μ := by
    simpa only [Real.norm_eq_abs, Pi.mul_def] using ht.norm.integrable_mul ht
  rw [integral_add ht.integrable_sq ho, hs, hodd, add_zero, one_smul]

/-- A rank-one Gaussian and a nonlinear Lipschitz test have a nonzero correction. -/
theorem singular_gaussian_witness :
    (∀ u, LipschitzWith 2 (fun v => nonlinearTest v u)) ∧
    MemLp (fun p : Plane × Unit => nonlinearTest (singularMap p.1) p.2) 2
      ((stdGaussian Plane).prod (Measure.dirac ())) ∧
    (singularMap.comp singularMap.adjoint) e₁ = 0 ∧ e₁ ≠ 0 ∧
    Module.finrank ℝ (singularMap.comp singularMap.adjoint).range < 2 ∧
    (singularMap.comp singularMap.adjoint) e₀ = e₀ ∧
    gaussianCovector (Measure.dirac ()) singularMap nonlinearTest = e₀ ∧
    ‖gaussianCovector (Measure.dirac ()) singularMap nonlinearTest‖ = 1 ∧
    nonlinearTest e₀ () + nonlinearTest (-e₀) () ≠ 2 * nonlinearTest 0 () ∧
    ∃ c ∈ (singularMap.comp singularMap.adjoint).range,
      singularMap (singularMap.adjoint c) = gaussianCovector (Measure.dirac ()) singularMap nonlinearTest ∧
      ‖c‖ ≤ 2 := by
  have he : ⟪e₀, e₁⟫ = 0 := by
    exact (EuclideanSpace.basisFun (Fin 2) ℝ).orthonormal.inner_eq_zero (by decide)
  have hzero : (singularMap.comp singularMap.adjoint) e₁ = 0 := by
    simp [singularMap, InnerProductSpace.rankOne_apply, he]
  have hne : e₁ ≠ 0 := (EuclideanSpace.basisFun (Fin 2) ℝ).toBasis.ne_zero 1
  have hrank : Module.finrank ℝ (singularMap.comp singularMap.adjoint).range < 2 := by
    let S := (singularMap.comp singularMap.adjoint).toLinearMap
    have hk : 0 < Module.finrank ℝ S.ker := by
      apply Module.finrank_pos_iff_exists_ne_zero.mpr
      refine ⟨⟨e₁, hzero⟩, ?_⟩
      intro h
      exact hne (congrArg Subtype.val h)
    have hn := S.finrank_range_add_finrank_ker
    have hd : Module.finrank ℝ Plane = 2 := finrank_euclideanSpace_fin
    rw [hd] at hn
    change Module.finrank ℝ S.range < 2
    omega
  refine ⟨test_lipschitz, test_memLp, hzero, hne, hrank, ?_, singular_covector, ?_, ?_, ?_⟩
  · simp [singularMap, InnerProductSpace.rankOne_apply, norm_e₀]
  · rw [singular_covector, norm_e₀]
  · simp only [nonlinearTest, inner_neg_right, inner_zero_right, inner_e₀]
    norm_num
  · exact gaussian_covariance_solution (Measure.dirac ()) singularMap nonlinearTest 2 test_lipschitz test_memLp

def diagonalMatrix (t : ℝ) : Matrix (Fin 2) (Fin 2) ℝ := Matrix.diagonal ![1, t]
def diagonalMap (t : ℝ) : Plane →L[ℝ] Plane := (diagonalMatrix t).toEuclideanLin.toContinuousLinearMap

private lemma diagonal_gram (t : ℝ) (x : Plane) :
    ‖diagonalMap t x‖ ^ 2 = ⟪x, diagonalMap (t ^ 2) x⟫ := by
  simp [diagonalMap, diagonalMatrix, Matrix.toEuclideanLin, Matrix.toLpLin_apply,
    EuclideanSpace.real_norm_sq_eq, PiLp.inner_apply, Fin.sum_univ_two, Matrix.mulVec_diagonal]
  ring

private lemma diagonal_history (t : ℝ) :
    Matrix.gram ℝ ![e₀, t • e₁] = diagonalMatrix (t ^ 2) := by
  have h01 : ⟪e₀, e₁⟫ = 0 :=
    (EuclideanSpace.basisFun (Fin 2) ℝ).orthonormal.inner_eq_zero (by decide)
  ext i j
  fin_cases i
  · fin_cases j
    · change ⟪e₀, e₀⟫ = 1
      exact inner_e₀
    · change ⟪e₀, t • e₁⟫ = 0
      rw [real_inner_smul_right, h01, mul_zero]
  · fin_cases j
    · change ⟪t • e₁, e₀⟫ = 0
      rw [real_inner_comm, real_inner_smul_right, h01, mul_zero]
    · change ⟪t • e₁, t • e₁⟫ = t ^ 2
      rw [real_inner_smul_left, real_inner_smul_right, real_inner_self_eq_norm_sq, norm_e₁]
      ring

private lemma diagonal_rank_zero : (diagonalMatrix 0).rank = 1 := by
  classical
  rw [diagonalMatrix, Matrix.rank_diagonal]
  norm_num [Fintype.card_subtype, Finset.univ_fin2, Finset.filter_insert, Finset.filter_singleton]

private lemma diagonal_rank {t : ℝ} (ht : t ≠ 0) : (diagonalMatrix t).rank = 2 := by
  rw [Matrix.rank_of_det_ne_zero]
  · rfl
  · simpa [diagonalMatrix, Matrix.det_diagonal, Fin.prod_univ_two] using ht

private lemma diagonal_axis₀ (t : ℝ) : diagonalMap t e₀ = e₀ := by
  ext i
  fin_cases i
  all_goals simp [diagonalMap, diagonalMatrix, e₀, Matrix.toEuclideanLin, Matrix.toLpLin_apply,
    EuclideanSpace.basisFun_apply]

private lemma diagonal_axis₁ (t : ℝ) : diagonalMap t e₁ = t • e₁ := by
  ext i
  fin_cases i
  all_goals simp [diagonalMap, diagonalMatrix, e₁, Matrix.toEuclideanLin, Matrix.toLpLin_apply,
    EuclideanSpace.basisFun_apply]

private lemma norm_coeff : ‖e₀ + e₁‖ ≤ (2 : ℝ) := by
  apply (norm_add_le _ _).trans
  rw [norm_e₀, norm_e₁]
  norm_num

def step (n : ℕ) : ℝ := 1 / ((n : ℝ) + 1)

/-- The fitted values converge through a two-to-one rank drop although the coefficients miss a₀. -/
theorem rank_change_witness :
    Filter.Tendsto (fun n => diagonalMatrix (step n ^ 2)) Filter.atTop (nhds (diagonalMatrix 0)) ∧
    (diagonalMatrix 0).rank = 1 ∧ ‖e₀‖ = 1 ∧ e₀ + e₁ ≠ e₀ ∧
    Matrix.gram ℝ ![e₀, (0 : Plane)] = diagonalMatrix 0 ∧
    (∀ n, (diagonalMatrix (step n ^ 2)).rank = 2 ∧
      Matrix.gram ℝ ![e₀, step n • e₁] = diagonalMatrix (step n ^ 2) ∧
      (∀ x, ‖diagonalMap (step n) x‖ ^ 2 = ⟪x, diagonalMap (step n ^ 2) x⟫) ∧
      diagonalMap (step n ^ 2) (e₀ + e₁) = e₀ + step n ^ 2 • e₁ ∧
      diagonalMap 0 e₀ = e₀ ∧ ‖e₀ + e₁‖ ≤ 2 ∧
      ‖diagonalMap (step n) (e₀ + e₁) - diagonalMap 0 e₀‖ = step n ∧
      ‖diagonalMap (step n) (e₀ + e₁) - diagonalMap 0 e₀‖ ≤
        2 * Real.sqrt (∑ i, ‖(diagonalMap (step n) - diagonalMap 0)
          (EuclideanSpace.basisFun (Fin 2) ℝ i)‖ ^ 2) +
        Real.sqrt (4 * (2 * ‖diagonalMap (step n ^ 2) - diagonalMap 0‖ +
          ‖(e₀ + step n ^ 2 • e₁) - e₀‖))) ∧
    Filter.Tendsto (fun n => ‖diagonalMap (step n) (e₀ + e₁) - diagonalMap 0 e₀‖)
      Filter.atTop (nhds 0) := by
  have hstep : Filter.Tendsto step Filter.atTop (nhds 0) := tendsto_one_div_add_atTop_nhds_zero_nat
  have hpos (n) : 0 < step n := by
    unfold step
    positivity
  have hfit (n) : ‖diagonalMap (step n) (e₀ + e₁) - diagonalMap 0 e₀‖ = step n := by
    rw [map_add, diagonal_axis₀, diagonal_axis₁, diagonal_axis₀, add_sub_cancel_left, norm_smul]
    rw [norm_e₁, mul_one, Real.norm_eq_abs, abs_of_pos (hpos n)]
  refine ⟨?_, diagonal_rank_zero, norm_e₀, ?_, ?_, ?_, ?_⟩
  · have hc : Continuous (fun t : ℝ => diagonalMatrix (t ^ 2)) := by
      apply continuous_pi
      intro i
      apply continuous_pi
      intro j
      fin_cases i
      all_goals fin_cases j
      all_goals norm_num [diagonalMatrix, Matrix.diagonal_apply]
      all_goals fun_prop
    simpa only [zero_pow two_ne_zero, Function.comp_def] using hc.continuousAt.tendsto.comp hstep
  · intro h
    have he : e₁ = 0 := add_left_cancel (show e₀ + e₁ = e₀ + 0 by simpa using h)
    exact (EuclideanSpace.basisFun (Fin 2) ℝ).toBasis.ne_zero 1 he
  · simpa using diagonal_history 0
  · intro n
    have hnormal : diagonalMap (step n ^ 2) (e₀ + e₁) = e₀ + step n ^ 2 • e₁ := by
      rw [map_add, diagonal_axis₀, diagonal_axis₁]
    refine ⟨diagonal_rank (pow_ne_zero 2 (ne_of_gt (hpos n))), diagonal_history _, diagonal_gram _, hnormal,
      diagonal_axis₀ _, norm_coeff, hfit n, ?_⟩
    have h := normalEquations_basis_estimate (EuclideanSpace.basisFun (Fin 2) ℝ)
      (diagonalMap (step n)) (diagonalMap 0) (diagonalMap (step n ^ 2)) (diagonalMap 0)
      (e₀ + step n ^ 2 • e₁) e₀ (e₀ + e₁) e₀ 2 (by norm_num)
      (by simpa using diagonal_gram 0) hnormal (diagonal_axis₀ 0) norm_coeff (by
        rw [norm_e₀]
        norm_num)
    simpa only [show (2 : ℝ) * 2 = 4 by norm_num] using h
  · simpa only [hfit] using hstep

end Witnesses

#print axioms gaussian_covariance_bound
#print axioms gaussian_covariance_solution
#print axioms normalEquations_L2
#print axioms psd_sqrt_coupling
#print axioms singular_gaussian_witness
#print axioms rank_change_witness

end TensorEngine.VardimReal.Identify

