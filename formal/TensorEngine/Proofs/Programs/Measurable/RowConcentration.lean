/- Measurable Gaussian row concentration (P76 Lemma 4.1 and its use through Cor. 4.2, gap G5a).

   For T ~ N(0, R) with R_ii = 1, 0 ⪯ R ⪯ 2I, every order s and Borel f_i with (1/n)Σ E|f_i(N)|^(4s+4) ≤ M,
   P(|(1/n)Σ (f_i(T_i) − E f_i(N))| ≥ η) ≤ 𝒢(s, M, η)/nˢ (`projected_gaussian_measurable_concentration`): the product
   inequality (4.5) (`gaussian_product_ineq_R_le_2I`) feeds `concentration_of_prodIneq`. By Cor. 4.2 this applies to
   the standardised projected innovations D^{-1/2}(I − P)e of e ~ N(0, I) when every leverage P_ii is ≤ ½
   (`projected_innovation_concentration`). -/
import TensorEngine.Proofs.Programs.Measurable.Concentration
import TensorEngine.Proofs.Programs.Measurable.ProductIneq
import TensorEngine.Proofs.Programs.Measurable.Projected

open MeasureTheory ProbabilityTheory Matrix

noncomputable section

namespace TensorEngine.Programs.Measurable

variable {n : ℕ} {R : Matrix (Fin n) (Fin n) ℝ}

/-- N(0, R) with R_ii = 1, 0 ⪯ R ⪯ 2I satisfies the product inequality (4.5). -/
lemma prodIneq_multivariateGaussian (hR : R.PosSemidef) (hdiag : ∀ i, R i i = 1)
    (h2 : ((2 : ℝ) • 1 - R).PosSemidef) : ProdIneq (multivariateGaussian 0 R) :=
  fun _ hmeas _ _ hc hb => gaussian_product_ineq_R_le_2I hR hdiag h2 hmeas hc hb

/-- P76 Lemma 4.1 at order s: for T ~ N(0, R) with R_ii = 1, 0 ⪯ R ⪯ 2I, and Borel f_i with
(1/n)Σ E|f_i(N)|^(4s+4) ≤ M, P(|(1/n)Σ (f_i(T_i) − E f_i(N))| ≥ η) ≤ 𝒢(s, M, η)/nˢ. -/
theorem projected_gaussian_measurable_concentration (hR : R.PosSemidef) (hdiag : ∀ i, R i i = 1)
    (h2 : ((2 : ℝ) • 1 - R).PosSemidef) (s : ℕ) {f : Fin n → ℝ → ℝ} (hf : ∀ i, Measurable (f i))
    (hm : ∀ i, MemLp (f i) (4 * s + 4 : ℕ) (gaussianReal 0 1)) {M η : ℝ} (hη : 0 < η)
    (hM : (n : ℝ)⁻¹ * ∑ i, ∫ x, |f i x| ^ (4 * s + 4) ∂gaussianReal 0 1 ≤ M) :
    (multivariateGaussian 0 R).real {T | η ≤ |(n : ℝ)⁻¹ * ∑ i, (f i (T i) - ∫ x, f i x ∂gaussianReal 0 1)|} ≤
      concG s M η / n ^ s :=
  concentration_of_prodIneq (prodIneq_multivariateGaussian hR hdiag h2) (map_eval_multivariateGaussian hR hdiag)
    s hf hm hη hM

/-- Lemma 4.1 through Cor. 4.2: for an orthogonal projection P with leverages P_ii ≤ ½ and e ~ N(0, I), the
standardised innovations u = D^{-1/2}(I − P)e satisfy P(|(1/n)Σ (f_i(u_i) − E f_i(N))| ≥ η) ≤ 𝒢(s, M, η)/nˢ. -/
theorem projected_innovation_concentration {P : Matrix (Fin n) (Fin n) ℝ} (hs : Pᵀ = P) (hP : P * P = P)
    (hlev : ∀ i, P i i ≤ 1 / 2) (s : ℕ) {f : Fin n → ℝ → ℝ} (hf : ∀ i, Measurable (f i))
    (hm : ∀ i, MemLp (f i) (4 * s + 4 : ℕ) (gaussianReal 0 1)) {M η : ℝ} (hη : 0 < η)
    (hM : (n : ℝ)⁻¹ * ∑ i, ∫ x, |f i x| ^ (4 * s + 4) ∂gaussianReal 0 1 ≤ M) :
    (stdGaussian (EuclideanSpace ℝ (Fin n))).real {e | η ≤ |(n : ℝ)⁻¹ *
      ∑ i, (f i (toEuclideanCLM (𝕜 := ℝ) (projStd P) e i) - ∫ x, f i x ∂gaussianReal 0 1)|} ≤
      concG s M η / n ^ s := by
  have hdiag : ∀ i, projCorr P i i = 1 := fun i => projCorr_diag ((hlev i).trans_lt (by norm_num))
  have hconc := projected_gaussian_measurable_concentration (projCorr_posSemidef hs hP) hdiag
    (projCorr_le_two hs hP hlev) s hf hm hη hM
  have hset : MeasurableSet {T : EuclideanSpace ℝ (Fin n) |
      η ≤ |(n : ℝ)⁻¹ * ∑ i, (f i (T i) - ∫ x, f i x ∂gaussianReal 0 1)|} :=
    measurableSet_le measurable_const (measurable_const.mul (Finset.measurable_sum _ fun i _ =>
      ((hf i).comp (EuclideanSpace.proj i).continuous.measurable).sub_const _)).abs
  rwa [← map_stdGaussian_projStd hs hP,
    map_measureReal_apply (toEuclideanCLM (𝕜 := ℝ) (projStd P)).continuous.measurable hset] at hconc

end TensorEngine.Programs.Measurable
