/- A lower bound for a weighted Gaussian activation moment using one event. -/
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.Probability.Distributions.Gaussian.Real

open MeasureTheory ProbabilityTheory Set

noncomputable section

namespace TensorEngine.LongTraining

/-- An event of mass at least p on which the weight is at least one suffices.
    The bound follows by integrating the tangent inequality for the exponential. -/
theorem weighted_exp_lower_of_event {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {A v : Ω → ℝ} {E : Set Ω}
    (hA : Measurable A) (hv : Measurable v)
    (hA2 : Integrable (fun x => A x ^ 2) μ) (hv2 : Integrable (fun x => v x ^ 2) μ)
    (hE : MeasurableSet E) {p Q κ : ℝ} (hp : 0 < p) (hκ : 0 ≤ κ)
    (hpE : p ≤ μ.real E) (hweight : ∀ x ∈ E, 1 ≤ v x ^ 2)
    (hQ : ∫ x, A x ^ 2 ∂μ ≤ Q) :
    p * Real.exp (-(κ * Q / p)) ≤
      ∫ x, v x ^ 2 * Real.exp (-(κ * A x ^ 2)) ∂μ := by
  have hQ0 : 0 ≤ Q := (integral_nonneg fun x => sq_nonneg (A x)).trans hQ
  let K := κ * Q / p
  have hK : 0 ≤ K := by dsimp [K]; positivity
  have hKp : K * p = κ * Q := by dsimp [K]; exact div_mul_cancel₀ _ hp.ne'
  have hexp : Integrable (fun x => Real.exp (-(κ * A x ^ 2))) μ := by
    refine Integrable.of_bound (by fun_prop) 1 (Filter.Eventually.of_forall fun x => ?_)
    rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), Real.exp_le_one_iff]
    exact neg_nonpos.mpr (mul_nonneg hκ (sq_nonneg _))
  have hprod : Integrable (fun x => v x ^ 2 * Real.exp (-(κ * A x ^ 2))) μ := by
    refine hv2.mono' (by fun_prop) (Filter.Eventually.of_forall fun x => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    apply mul_le_of_le_one_right (sq_nonneg _)
    exact Real.exp_le_one_iff.mpr (neg_nonpos.mpr (mul_nonneg hκ (sq_nonneg _)))
  have hlin : Integrable (fun x => Real.exp (-K) * (1 + K - κ * A x ^ 2)) μ :=
    ((integrable_const (1 + K)).sub (hA2.const_mul κ)).const_mul _
  have htangent (x : Ω) : Real.exp (-K) * (1 + K - κ * A x ^ 2) ≤
      Real.exp (-(κ * A x ^ 2)) := by
    have h := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (K - κ * A x ^ 2))
      (Real.exp_pos (-K)).le
    rw [← Real.exp_add] at h
    convert h using 1 <;> congr 1 <;> ring
  have hAQ : ∫ x in E, A x ^ 2 ∂μ ≤ Q :=
    (setIntegral_le_integral hA2 (Filter.Eventually.of_forall fun x => sq_nonneg _)).trans hQ
  calc
    _ ≤ Real.exp (-K) * ((1 + K) * μ.real E - κ * ∫ x in E, A x ^ 2 ∂μ) := by
      have hmass := mul_le_mul_of_nonneg_left hpE (show 0 ≤ 1 + K by linarith)
      have hmom := mul_le_mul_of_nonneg_left hAQ hκ
      have hlow : p ≤ (1 + K) * μ.real E - κ * ∫ x in E, A x ^ 2 ∂μ := by
        nlinarith
      simpa [K, mul_comm] using mul_le_mul_of_nonneg_left hlow (Real.exp_pos (-K)).le
    _ = ∫ x in E, Real.exp (-K) * (1 + K - κ * A x ^ 2) ∂μ := by
      rw [integral_const_mul, integral_sub (integrable_const _) (hA2.const_mul κ).integrableOn,
        setIntegral_const, integral_const_mul, smul_eq_mul]
      ring
    _ ≤ ∫ x in E, Real.exp (-(κ * A x ^ 2)) ∂μ :=
      setIntegral_mono_on hlin.integrableOn hexp.integrableOn hE (fun x _ => htangent x)
    _ ≤ ∫ x in E, v x ^ 2 * Real.exp (-(κ * A x ^ 2)) ∂μ :=
      setIntegral_mono_on hexp.integrableOn hprod.integrableOn hE (fun x hx =>
        le_mul_of_one_le_left (Real.exp_pos _).le (hweight x hx))
    _ ≤ _ := setIntegral_le_integral hprod (Filter.Eventually.of_forall fun x => by positivity)

/-- An elementary lower bound for a unit interval in the Gaussian tail. -/
def gaussianTailIntervalLower (R : ℝ) : ℝ :=
  (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-((R + 2) ^ 2) / 2)

theorem gaussianTailIntervalLower_pos (R : ℝ) : 0 < gaussianTailIntervalLower R := by
  unfold gaussianTailIntervalLower
  positivity

theorem gaussian_interval_mass_lower {R : ℝ} (hR : 0 ≤ R) :
    gaussianTailIntervalLower R ≤ (gaussianReal 0 1).real (Icc (R + 1) (R + 2)) := by
  rw [measureReal_def, gaussianReal_apply_eq_integral 0 (by norm_num : (1 : NNReal) ≠ 0),
    ENNReal.toReal_ofReal (integral_nonneg fun x => gaussianPDFReal_nonneg _ _ _)]
  have h := setIntegral_ge_of_const_le (μ := volume) (s := Icc (R + 1) (R + 2))
    measurableSet_Icc isCompact_Icc.measure_lt_top.ne
    (f := gaussianPDFReal 0 1) (c := gaussianTailIntervalLower R) (fun x hx => ?_)
    (integrable_gaussianPDFReal 0 1).integrableOn
  · have hlength : R + 2 - (R + 1) = 1 := by ring
    simpa [measureReal_def, Real.volume_Icc, hlength] using h
  · simp only [gaussianTailIntervalLower, gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero]
    apply mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (by positivity)
    nlinarith [hx.1, hx.2, sq_nonneg (R + 2 - x)]

/-- A weight within R of a standard Gaussian is at least one on a fixed tail interval. -/
theorem gaussian_weighted_exp_lower {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {A v Z : Ω → ℝ}
    (hA : Measurable A) (hv : Measurable v) (hZ : Measurable Z)
    (hA2 : Integrable (fun x => A x ^ 2) μ) (hv2 : Integrable (fun x => v x ^ 2) μ)
    (hZlaw : μ.map Z = gaussianReal 0 1) {R Q κ : ℝ}
    (hR : 0 ≤ R) (hκ : 0 ≤ κ) (hclose : ∀ x, |v x - Z x| ≤ R)
    (hQ : ∫ x, A x ^ 2 ∂μ ≤ Q) :
    gaussianTailIntervalLower R * Real.exp (-(κ * Q / gaussianTailIntervalLower R)) ≤
      ∫ x, v x ^ 2 * Real.exp (-(κ * A x ^ 2)) ∂μ := by
  apply weighted_exp_lower_of_event μ hA hv hA2 hv2
    (hZ measurableSet_Icc) (gaussianTailIntervalLower_pos R) hκ
    (E := Z ⁻¹' Icc (R + 1) (R + 2))
  · have heq : μ.real (Z ⁻¹' Icc (R + 1) (R + 2)) =
        (gaussianReal 0 1).real (Icc (R + 1) (R + 2)) := by
      rw [measureReal_def, ← Measure.map_apply hZ measurableSet_Icc, hZlaw, measureReal_def]
    rw [heq]
    exact gaussian_interval_mass_lower hR
  · intro x hx
    have hz : R + 1 ≤ Z x := hx.1
    have hc := (neg_le_abs (v x - Z x)).trans (hclose x)
    nlinarith
  · exact hQ

#print axioms weighted_exp_lower_of_event

#print axioms gaussian_interval_mass_lower

#print axioms gaussian_weighted_exp_lower

end TensorEngine.LongTraining
