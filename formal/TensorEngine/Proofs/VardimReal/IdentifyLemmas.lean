import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.Analysis.InnerProductSpace.Projection.Reflection
import Mathlib.Analysis.InnerProductSpace.Positive
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.MeasureTheory.Function.LpSeminorm.Prod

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

/-- A right-hand side bounded by L‖S w‖ has a solution in the range of norm at most L. -/
theorem bounded_range_solution [FiniteDimensional ℝ E] (S : E →ₗ[ℝ] E)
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

/-- The independent auxiliary input is represented by the second factor of a product measure. -/
def gaussianCovector (A : E →L[ℝ] E) (F : E → U → ℝ) : E :=
  ∫ p : E × U, F (A p.1) p.2 • A p.1 ∂(stdGaussian E).prod ν

/-- The standard Gaussian has identity covariance. -/
theorem integral_inner_sq_stdGaussian (q : E) : ∫ g, ⟪q, g⟫ ^ 2 ∂stdGaussian E = ‖q‖ ^ 2 := by
  have h := congrArg (fun B : E →L[ℝ] E →L[ℝ] ℝ => B q q) (covarianceBilin_stdGaussian (E := E))
  rw [covarianceBilin_apply IsGaussian.memLp_two_id] at h
  have h0 : ∫ x, id x ∂stdGaussian E = 0 := integral_id_stdGaussian
  simp only [h0, sub_zero, ← pow_two] at h
  rw [h, innerSL_apply_apply, real_inner_self_eq_norm_sq]

/-- Gaussian reflection: a difference bound with weight Φ, averaged against ⟨q, g⟩², bounds the covector. -/
theorem gaussian_covariance_bound_of_weight (A : E →L[ℝ] E) (F : E → U → ℝ) (Φ : E → ℝ) (B : ℝ)
    (hΦ : ∀ u g g', ‖g'‖ = ‖g‖ → |F (A g) u - F (A g') u| ≤ Φ g * ‖A g - A g'‖)
    (hΦi : ∀ q, Integrable (fun g => Φ g * ⟪q, g⟫ ^ 2) (stdGaussian E))
    (hB : ∀ q, ∫ g, Φ g * ⟪q, g⟫ ^ 2 ∂stdGaussian E ≤ B * ‖q‖ ^ 2)
    (hF : MemLp (fun p : E × U => F (A p.1) p.2) 2 ((stdGaussian E).prod ν)) (w : E) :
    |⟪w, gaussianCovector ν A F⟫| ≤ B * ‖A (A.adjoint w)‖ := by
  let P := (stdGaussian E).prod ν
  have hG : MemLp (fun p : E × U => p.1) 2 P := IsGaussian.memLp_two_id.comp_fst ν
  have hV := A.comp_memLp' hG
  have hi : Integrable (fun p : E × U => F (A p.1) p.2 • A p.1) P :=
    memLp_one_iff_integrable.mp (hF.smul hV)
  rw [gaussianCovector, ← integral_inner hi]
  simp_rw [inner_smul_right, ← A.adjoint_inner_left]
  let q := A.adjoint w
  change |∫ p : E × U, F (A p.1) p.2 * ⟪q, p.1⟫ ∂P| ≤ B * ‖A q‖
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
      |f p + f (e p)| ≤ (2 * ‖A q‖ / ‖q‖ ^ 2) * (Φ p.1 * ⟪q, p.1⟫ ^ 2) := by
    have hl := hΦ p.2 p.1 (r p.1) (r.norm_map p.1)
    have hd : A p.1 - A (r p.1) = (2 * (⟪q, p.1⟫ / ‖q‖ ^ 2)) • A q := by
      rw [hr, map_sub, map_smul]
      abel
    rw [hd, norm_smul, Real.norm_eq_abs] at hl
    have hab : |f p + f (e p)| = |F (A p.1) p.2 - F (A (r p.1)) p.2| * |⟪q, p.1⟫| := by
      change |F (A p.1) p.2 * ⟪q, p.1⟫ + F (A (r p.1)) p.2 * ⟪q, r p.1⟫| = _
      rw [hqr, show F (A p.1) p.2 * ⟪q, p.1⟫ + F (A (r p.1)) p.2 * -⟪q, p.1⟫ =
        (F (A p.1) p.2 - F (A (r p.1)) p.2) * ⟪q, p.1⟫ by ring, abs_mul]
    rw [hab]
    calc
      _ ≤ (Φ p.1 * (|2 * (⟪q, p.1⟫ / ‖q‖ ^ 2)| * ‖A q‖)) * |⟪q, p.1⟫| :=
        mul_le_mul_of_nonneg_right hl (abs_nonneg _)
      _ = _ := by
        simp only [abs_mul, abs_div, abs_pow, abs_norm]
        norm_num
        field_simp
        rw [sq_abs]
        ring
  have hbound : Integrable (fun p : E × U => (2 * ‖A q‖ / ‖q‖ ^ 2) * (Φ p.1 * ⟪q, p.1⟫ ^ 2)) P :=
    ((hΦi q).comp_fst ν).const_mul _
  have hiBound : |∫ p, f p + f (e p) ∂P| ≤ 2 * B * ‖A q‖ := by
    calc
      _ ≤ ∫ p, |f p + f (e p)| ∂P := abs_integral_le_integral_abs
      _ ≤ ∫ p : E × U, (2 * ‖A q‖ / ‖q‖ ^ 2) * (Φ p.1 * ⟪q, p.1⟫ ^ 2) ∂P :=
        integral_mono (hf.add hfe).abs hbound hpoint
      _ ≤ (2 * ‖A q‖ / ‖q‖ ^ 2) * (B * ‖q‖ ^ 2) := by
        rw [integral_const_mul, integral_fun_fst (fun x : E => Φ x * ⟪q, x⟫ ^ 2), probReal_univ, one_smul]
        exact mul_le_mul_of_nonneg_left (hB q) (by positivity)
      _ = _ := by
        field_simp
  change |∫ p, f p ∂P| ≤ _
  rw [hid, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  linarith

/-- Gaussian reflection gives the sharp covariance inequality, including zero-variance directions. -/
theorem gaussian_covariance_bound (A : E →L[ℝ] E) (F : E → U → ℝ) (L : ℝ≥0)
    (hLip : ∀ u, LipschitzWith L (fun v => F v u))
    (hF : MemLp (fun p : E × U => F (A p.1) p.2) 2 ((stdGaussian E).prod ν)) (w : E) :
    |⟪w, gaussianCovector ν A F⟫| ≤ L * ‖A (A.adjoint w)‖ :=
  gaussian_covariance_bound_of_weight ν A F (fun _ => L) L
    (fun u g g' _ => by simpa [Real.dist_eq, dist_eq_norm] using (hLip u).dist_le_mul (A g) (A g'))
    (fun q => (IsGaussian.memLp_two_id.const_inner q).integrable_sq.const_mul _)
    (fun q => by rw [integral_const_mul, integral_inner_sq_stdGaussian]) hF w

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
theorem normalEquations_basis_estimate [FiniteDimensional ℝ E] {K : ℕ}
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

#print axioms gaussian_covariance_bound
#print axioms gaussian_covariance_solution
#print axioms normalEquations_L2
#print axioms psd_sqrt_coupling

end TensorEngine.VardimReal.Identify

