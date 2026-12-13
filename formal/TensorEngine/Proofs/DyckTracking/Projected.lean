/- CLT-scale estimates for the projected innovations used by the variable-width resampling law. -/
import TensorEngine.Proofs.DyckTracking.Variance
import TensorEngine.Proofs.Programs.Measurable.RowConcentration

open MeasureTheory ProbabilityTheory Matrix Real
open scoped NNReal

noncomputable section

namespace TensorEngine.DyckTracking

open Programs Programs.Measurable

variable {n : ℕ} {P : Matrix (Fin n) (Fin n) ℝ}

local notation "γ" => gaussianReal 0 1

/-- Average deviation of the tests on the standardised innovations, relative to their Gaussian means. -/
def deviation (P : Matrix (Fin n) (Fin n) ℝ) (f : Fin n → ℝ → ℝ) (e : Fin n → ℝ) : ℝ :=
  (n : ℝ)⁻¹ * ∑ i, (f i ((projStd P *ᵥ e) i) - ∫ x, f i x ∂γ)

def innovation (P : Matrix (Fin n) (Fin n) ℝ) : (Fin n → ℝ) → EuclideanSpace ℝ (Fin n) :=
  toEuclideanCLM (𝕜 := ℝ) (projStd P) ∘ WithLp.toLp 2

lemma measurable_innovation (P : Matrix (Fin n) (Fin n) ℝ) : Measurable (innovation P) :=
  (toEuclideanCLM (𝕜 := ℝ) (projStd P)).continuous.measurable.comp (WithLp.measurable_toLp 2 _)

variable (hs : Pᵀ = P) (hP : P * P = P) (hd : ∀ i, P i i ≤ 1 / 2)
include hs hP hd

lemma innovation_law :
    ProdIneq ((stdPi n).map (innovation P)) ∧
    ∀ i, ((stdPi n).map (innovation P)).map (fun T => T i) = γ := by
  have hdiag : ∀ i, projCorr P i i = 1 := fun i => projCorr_diag ((hd i).trans_lt (by norm_num))
  rw [innovation, ← Measure.map_map (toEuclideanCLM (𝕜 := ℝ) (projStd P)).continuous.measurable
    (WithLp.measurable_toLp 2 _), stdPi, map_pi_eq_stdGaussian, map_stdGaussian_projStd hs hP]
  exact ⟨prodIneq_multivariateGaussian (projCorr_posSemidef hs hP) hdiag (projCorr_le_two hs hP hd),
    map_eval_multivariateGaussian (projCorr_posSemidef hs hP) hdiag⟩

variable {f : Fin n → ℝ → ℝ}

lemma projected_mgf (hn : 0 < n) (hf : ∀ i, Measurable (f i)) {B : ℝ} (hB : 0 ≤ B)
    (hb : ∀ i x, |f i x| ≤ B) :
    HasSubgaussianMGF (deviation P f) ⟨2 * B ^ 2 / n, by positivity⟩ (stdPi n) := by
  have h := HasSubgaussianMGF.of_map (measurable_innovation P).aemeasurable
    (hasSubgaussianMGF_avg (innovation_law hs hP hd).1 hn hB hf hb)
  exact h

/-- Lemma II.2(2), both tails, with 4 in place of 16. -/
theorem projected_exponential (hn : 0 < n) (hf : ∀ i, Measurable (f i)) {B η : ℝ}
    (hB : 0 < B) (hb : ∀ i x, |f i x| ≤ B) (hη : 0 < η) :
    stdPi n {e | η ≤ |deviation P f e|} ≤ ENNReal.ofReal (2 * exp (-(n * η^2) / (4 * B^2))) := by
  have h := projected_mgf hs hP hd hn hf hB.le hb
  rw [← ENNReal.ofReal_toReal (measure_ne_top _ _)]
  apply ENNReal.ofReal_le_ofReal
  have hsub : {e | η ≤ |deviation P f e|} ⊆ {e | η ≤ deviation P f e} ∪ {e | η ≤ -deviation P f e} :=
    fun e he => le_abs.mp (show η ≤ |deviation P f e| from he)
  refine (measureReal_mono hsub).trans ((measureReal_union_le _ _).trans
    ((add_le_add (h.measure_ge_le hη.le) (h.neg.measure_ge_le hη.le)).trans_eq ?_))
  rw [← two_mul]
  congr 2
  change -η ^ 2 / (2 * (2 * B ^ 2 / n)) = _
  field_simp
  norm_num

/-- Mehler variance bound, with 2 instead of 3, for projections of any rank. -/
theorem projected_variance (hf : ∀ i, Measurable (f i)) (hi : ∀ i, MemLp (f i) 2 γ) :
    ∫ e, deviation P f e ^ 2 ∂stdPi n ≤ 2 / (n : ℝ)^2 * ∑ i, ∫ x, f i x ^ 2 ∂γ := by
  obtain ⟨hp, hm⟩ := innovation_law hs hP hd
  have h := variance_of_prodIneq hp hm hf hi
  rw [integral_map (measurable_innovation P).aemeasurable
    ((fluct_measurable hf).pow_const 2).aestronglyMeasurable] at h
  change ∫ e, ((n : ℝ)⁻¹ * fluct f (innovation P e)) ^ 2 ∂stdPi n ≤ _
  simp_rw [mul_pow, integral_const_mul]
  exact (mul_le_mul_of_nonneg_left h (sq_nonneg _)).trans_eq (by ring)

end TensorEngine.DyckTracking
