/- A polynomial times a Gaussian: the domination by the half-width Gaussian, integrability and the integral bound. -/
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.Analysis.SpecialFunctions.Exponential

open MeasureTheory Real Filter

noncomputable section

namespace TensorEngine

/-- A polynomial times `exp (-b y²)` is dominated by a multiple of the half-width Gaussian. -/
lemma poly_gauss_le (k : ℕ) {b : ℝ} (hb : 0 < b) (y : ℝ) :
    (1 + |y|)^k * exp (-b * y^2) ≤ 2^k * k.factorial * (2 / b)^k * exp (b / 2) * exp (-(b / 2) * y^2) := by
  have h1 : (1 + |y|)^k ≤ 2^k * (1 + y^2)^k := by
    rw [← mul_pow]
    exact pow_le_pow_left₀ (by positivity) (by nlinarith [sq_abs y, sq_nonneg (|y| - 1)]) k
  have h2 : (1 + y^2)^k ≤ k.factorial * (2 / b)^k * exp (b / 2) * exp (b / 2 * y^2) := by
    have := Real.pow_div_factorial_le_exp (b / 2 * (1 + y^2)) (by positivity) k
    rw [div_le_iff₀ (by positivity), mul_pow] at this
    have e : exp (b / 2 * (1 + y^2)) = exp (b / 2) * exp (b / 2 * y^2) := by
      rw [← exp_add]
      ring_nf
    rw [e] at this
    have hb2 : (b / 2)^k * (2 / b)^k = 1 := by
      rw [← mul_pow]
      field_simp
      simp
    calc (1 + y^2)^k = (2 / b)^k * ((b / 2)^k * (1 + y^2)^k) := by
          rw [← mul_assoc, mul_comm ((2 / b)^k), hb2, one_mul]
      _ ≤ (2 / b)^k * (exp (b / 2) * exp (b / 2 * y^2) * k.factorial) :=
          mul_le_mul_of_nonneg_left this (by positivity)
      _ = _ := by ring
  have h3 : (1 + |y|)^k ≤ 2^k * (k.factorial * (2 / b)^k * exp (b / 2) * exp (b / 2 * y^2)) :=
    h1.trans (mul_le_mul_of_nonneg_left h2 (by positivity))
  calc (1 + |y|)^k * exp (-b * y^2)
      ≤ (2^k * (k.factorial * (2 / b)^k * exp (b / 2) * exp (b / 2 * y^2))) * exp (-b * y^2) :=
        mul_le_mul_of_nonneg_right h3 (exp_pos _).le
    _ = 2^k * k.factorial * (2 / b)^k * exp (b / 2) * (exp (b / 2 * y^2) * exp (-b * y^2)) := by ring
    _ = _ := by
        rw [← exp_add]
        ring_nf

lemma integrable_poly_gauss (k : ℕ) {b : ℝ} (hb : 0 < b) :
    Integrable fun y : ℝ => (1 + |y|)^k * exp (-b * y^2) := by
  refine ((integrable_exp_neg_mul_sq (half_pos hb)).const_mul (2^k * (k.factorial : ℝ) * (2 / b)^k *
    exp (b / 2))).mono' (by fun_prop) (Eventually.of_forall fun y => ?_)
  rw [norm_eq_abs, abs_of_nonneg (by positivity)]
  exact poly_gauss_le k hb y

lemma integral_poly_gauss_le (N : ℕ) {c : ℝ} (hc : 0 < c) :
    ∫ y : ℝ, (1 + |y|)^N * exp (-c * y^2) ≤
      2^N * N.factorial * (2 / c)^N * exp (c / 2) * √(π / (c / 2)) := by
  have h := integral_mono (integrable_poly_gauss N hc)
    ((integrable_exp_neg_mul_sq (half_pos hc)).const_mul (2^N * (N.factorial : ℝ) * (2 / c)^N * exp (c / 2)))
    (poly_gauss_le N hc)
  rw [integral_const_mul, integral_gaussian] at h
  exact h

end TensorEngine
