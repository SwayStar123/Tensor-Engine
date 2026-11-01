/- Numerical Gaussian constants used to simplify the actual pivot floor. -/
import TensorEngine.Proofs.LongTraining.PivotBoundsWeighted
import TensorEngine.Proofs.LongTraining.SechVariance

open MeasureTheory ProbabilityTheory Set

noncomputable section

namespace TensorEngine.LongTraining

lemma gaussian_normalizing_ge_third : (1 / 3 : ℝ) ≤ (Real.sqrt (2 * Real.pi))⁻¹ := by
  have hs : Real.sqrt (2 * Real.pi) ≤ 3 := by
    apply (Real.sqrt_le_iff).2
    constructor
    · norm_num
    · nlinarith [Real.pi_le_four]
  have hp : 0 < Real.sqrt (2 * Real.pi) := by positivity
  simpa using (inv_le_inv₀ (by norm_num : (0 : ℝ) < 3) hp).2 hs

lemma sechVarianceMass_ge_tail_one : gaussianTailIntervalLower 1 ≤ sechVarianceMass := by
  apply le_min
  · rw [measureReal_def, gaussianReal_apply_eq_integral 0 (by norm_num : (1 : NNReal) ≠ 0),
      ENNReal.toReal_ofReal (integral_nonneg fun x => gaussianPDFReal_nonneg _ _ _)]
    have h := setIntegral_ge_of_const_le (μ := volume) (s := Icc (0 : ℝ) 1)
      measurableSet_Icc isCompact_Icc.measure_lt_top.ne
      (f := gaussianPDFReal 0 1) (c := gaussianTailIntervalLower 1) (fun x hx => ?_)
      (integrable_gaussianPDFReal 0 1).integrableOn
    · simpa [measureReal_def, Real.volume_Icc] using h
    · simp only [gaussianTailIntervalLower, gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero]
      apply mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (by positivity)
      nlinarith [hx.1, hx.2, sq_nonneg (1 - x)]
  · convert gaussian_interval_mass_lower (R := 1) (by norm_num) using 1 <;> norm_num

theorem sechVarianceMass_exp_lower : Real.exp (-100) ≤ sechVarianceMass / 4 := by
  have hn := gaussian_normalizing_ge_third
  have ht := sechVarianceMass_ge_tail_one
  have he := Real.add_one_le_exp (191 / 2 : ℝ)
  have heq : Real.exp (-(9 / 2 : ℝ)) = Real.exp (-100) * Real.exp (191 / 2) := by
    rw [← Real.exp_add]
    norm_num
  have hp := Real.exp_pos (-100)
  have h12 : 12 * Real.exp (-100) ≤ Real.exp (-(9 / 2 : ℝ)) := by rw [heq]; nlinarith
  have htail : Real.exp (-(9 / 2 : ℝ)) / 3 ≤ gaussianTailIntervalLower 1 := by
    unfold gaussianTailIntervalLower
    rw [show -((1 : ℝ) + 2) ^ 2 / 2 = -(9 / 2) by norm_num]
    nlinarith [mul_le_mul_of_nonneg_right hn (Real.exp_pos (-(9 / 2 : ℝ))).le]
  linarith

theorem gaussianTailIntervalLower_nat_exp (T : ℕ) :
    Real.exp (-(10 * ((T : ℝ) + 1) ^ 2)) ≤ gaussianTailIntervalLower T := by
  have hn := gaussian_normalizing_ge_third
  have hT : (0 : ℝ) ≤ T := Nat.cast_nonneg T
  let Q : ℝ := 10 * ((T : ℝ) + 1) ^ 2 - ((T : ℝ) + 2) ^ 2 / 2
  have hQ : 2 ≤ Q := by dsimp [Q]; nlinarith
  have he := Real.add_one_le_exp Q
  have heq : Real.exp (-((T : ℝ) + 2) ^ 2 / 2) =
      Real.exp (-(10 * ((T : ℝ) + 1) ^ 2)) * Real.exp Q := by
    rw [← Real.exp_add]
    congr 1
    dsimp [Q]
    ring
  have hp := Real.exp_pos (-(10 * ((T : ℝ) + 1) ^ 2))
  have h3 : 3 * Real.exp (-(10 * ((T : ℝ) + 1) ^ 2)) ≤
      Real.exp (-((T : ℝ) + 2) ^ 2 / 2) := by rw [heq]; nlinarith
  unfold gaussianTailIntervalLower
  have hmul := mul_le_mul_of_nonneg_right hn (Real.exp_pos (-((T : ℝ) + 2) ^ 2 / 2)).le
  nlinarith

#print axioms sechVarianceMass_exp_lower
#print axioms gaussianTailIntervalLower_nat_exp

end TensorEngine.LongTraining
