/- Gaussian moments used by the smooth-shift expectation bounds. -/
import Mathlib.MeasureTheory.Integral.Gamma
import TensorEngine.Proofs.Limits.Gaussian

open MeasureTheory ProbabilityTheory

namespace TensorEngine.ShiftExp

/-- `E |U|³ = 2 sqrt(2 / pi) τ³` for `U ~ N(0, τ²)`, with `τ > 0`. -/
theorem integral_abs_cube_gaussianReal (τ : NNReal) (hτ : τ ≠ 0) :
    ∫ u, |u| ^ 3 ∂(gaussianReal 0 (τ ^ 2)) =
      2 * Real.sqrt (2 / Real.pi) * (τ : ℝ) ^ 3 := by
  have hv : τ ^ 2 ≠ 0 := pow_ne_zero 2 hτ
  have hτ' : (0 : ℝ) < τ := NNReal.coe_pos.2 (bot_lt_iff_ne_bot.2 hτ)
  rw [integral_gaussianReal_eq_integral_smul hv]
  simp only [gaussianPDFReal, sub_zero, smul_eq_mul]
  change ∫ u : ℝ, (Real.sqrt (2 * Real.pi * (τ : ℝ) ^ 2))⁻¹ *
      Real.exp (-u ^ 2 / (2 * (τ : ℝ) ^ 2)) * |u| ^ 3 = _
  set C : ℝ := (Real.sqrt (2 * Real.pi * (τ : ℝ) ^ 2))⁻¹ with hC
  have hf : (fun u : ℝ => C * Real.exp (-u ^ 2 / (2 * (τ : ℝ) ^ 2)) * |u| ^ 3) =
      fun u => (fun t : ℝ => C * (t ^ 3 * Real.exp (-t ^ 2 / (2 * (τ : ℝ) ^ 2)))) |u| := by
    ext u
    simp only [sq_abs]
    ring
  rw [hf, integral_comp_abs
    (f := fun t : ℝ => C * (t ^ 3 * Real.exp (-t ^ 2 / (2 * (τ : ℝ) ^ 2)))),
    integral_const_mul]
  have hbase := integral_rpow_mul_exp_neg_mul_rpow (p := 2) (q := 3)
    (b := 1 / (2 * (τ : ℝ) ^ 2)) two_pos (by norm_num) (by positivity)
  have hGamma : Real.Gamma 2 = 1 := by
    rw [show (2 : ℝ) = 1 + 1 by norm_num, Real.Gamma_add_one one_ne_zero, Real.Gamma_one]
    norm_num
  have hi : ∫ t in Set.Ioi (0 : ℝ), t ^ 3 * Real.exp (-t ^ 2 / (2 * (τ : ℝ) ^ 2)) =
      2 * (τ : ℝ) ^ 4 := by
    rw [show ((3 : ℝ) + 1) / 2 = 2 by norm_num, hGamma,
      show (-((3 : ℝ) + 1)) / 2 = -2 by norm_num,
      Real.rpow_neg (by positivity), Real.rpow_two] at hbase
    convert hbase using 1
    · refine setIntegral_congr_fun measurableSet_Ioi fun t ht => ?_
      have hp : t ^ (3 : ℝ) = t ^ (3 : ℕ) := Real.rpow_natCast t 3
      rw [hp]
      apply congrArg (fun z : ℝ => t ^ 3 * z)
      apply congrArg Real.exp
      field_simp
      exact congrArg Neg.neg (Real.rpow_natCast t 2).symm
    · field_simp
  rw [hi, hC]
  have hsqrt : Real.sqrt (2 * Real.pi * (τ : ℝ) ^ 2) =
      Real.sqrt (2 * Real.pi) * τ := by
    rw [Real.sqrt_mul (by positivity), Real.sqrt_sq hτ'.le]
  rw [hsqrt]
  have hpi : 0 < Real.sqrt (2 * Real.pi) := Real.sqrt_pos.2 (by positivity)
  have hs : Real.sqrt (2 * Real.pi) * Real.sqrt (2 / Real.pi) = 2 := by
    rw [← Real.sqrt_mul (by positivity), show 2 * Real.pi * (2 / Real.pi) = 4 by
      field_simp
      ring]
    exact (Real.sqrt_eq_iff_eq_sq (by norm_num) (by norm_num)).2
      (show (4 : ℝ) = 2 ^ 2 by norm_num)
  field_simp
  nlinarith

/-- `E U² = τ²` for `U ~ N(0, τ²)`. -/
theorem integral_sq_gaussianReal_scale (τ : NNReal) :
    ∫ u, u ^ 2 ∂(gaussianReal 0 (τ ^ 2)) = (τ : ℝ) ^ 2 := by
  have h := variance_id_gaussianReal (μ := 0) (v := τ ^ 2)
  rw [variance_eq_integral aemeasurable_id] at h
  simpa [integral_id_gaussianReal] using h

/-- All absolute polynomial moments of a centred Gaussian are integrable. -/
lemma integrable_abs_pow_gaussianReal (p : ℕ) (v : NNReal) :
    Integrable (fun u : ℝ => |u| ^ p) (gaussianReal 0 v) :=
  Limits.integrable_abs_pow_gaussian p v

end TensorEngine.ShiftExp
