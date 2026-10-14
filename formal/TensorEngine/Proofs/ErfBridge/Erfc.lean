/- The tail of the normal CDF through the moments: 1 − Φ(√2 t) = e^{−t²} J_0(t) / √π (`one_sub_normCdf`), hence for
   t ≥ 0 Laplace's representation 1 − erf t = e^{−t²} / (√π (t + ρ_0(t))) (`one_sub_erf_eq`), where ρ_0 = J_1/J_0
   is the head of the continued fraction ρ_n (t + ρ_{n+1}) = (n+1)/2 (`Moments.lean`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.ErfBridge.Moments
import TensorEngine.Proofs.Gelu.Cdf

open MeasureTheory ProbabilityTheory Set

namespace TensorEngine.ErfBridge

open TensorEngine.Ops Gelu

/-- ∫_{(a, ∞)} f = ∫_{(0, ∞)} f(u + a). -/
lemma setIntegral_Ioi_shift (f : ℝ → ℝ) (a : ℝ) : ∫ x in Ioi a, f x = ∫ u in Ioi (0 : ℝ), f (u + a) := by
  rw [← integral_indicator measurableSet_Ioi, ← integral_indicator measurableSet_Ioi,
    ← integral_add_right_eq_self (fun x => (Ioi a).indicator f x) a]
  congr 1
  ext u
  by_cases hu : 0 < u
  · simp [indicator, hu]
  · have : ¬ (a < u + a) := by intro h; exact hu (by linarith)
    simp [indicator, hu, this]

/-- 1 − Φ(q) = ∫_{(q, ∞)} φ. -/
lemma one_sub_normCdf_eq (q : ℝ) : 1 - normCdf q = ∫ x in Ioi q, normPdf x := by
  rw [← normCdf_neg, normCdf_eq_integral]
  have := integral_comp_neg_Iic (-q) normPdf
  simp only [normPdf_neg, neg_neg] at this
  exact this

/-- 1 − Φ(√2 t) = e^{−t²} J_0(t) / √π. -/
theorem one_sub_normCdf (t : ℝ) : 1 - normCdf (Real.sqrt 2 * t) = Real.exp (-t ^ 2) * mom t 0 / Real.sqrt Real.pi := by
  have h2 : (0 : ℝ) < Real.sqrt 2 := by positivity
  rw [one_sub_normCdf_eq]
  have hs := integral_comp_mul_left_Ioi normPdf t h2
  rw [smul_eq_mul] at hs
  have hcalc : ∫ x in Ioi (Real.sqrt 2 * t), normPdf x = Real.sqrt 2 * ∫ x in Ioi t, normPdf (Real.sqrt 2 * x) := by
    rw [hs, ← mul_assoc, mul_inv_cancel₀ h2.ne', one_mul]
  rw [hcalc]
  have hform : ∀ x : ℝ, normPdf (Real.sqrt 2 * x) = (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-x ^ 2) := by
    intro x
    unfold normPdf
    congr 2
    rw [mul_pow, Real.sq_sqrt (by norm_num)]
    ring
  simp_rw [hform]
  rw [integral_const_mul, setIntegral_Ioi_shift (fun x => Real.exp (-x ^ 2)) t]
  have hexp : ∀ u : ℝ, Real.exp (-(u + t) ^ 2) = Real.exp (-t ^ 2) * Real.exp (-u ^ 2 - 2 * t * u) := by
    intro u
    rw [← Real.exp_add]; congr 1; ring
  simp_rw [hexp]
  rw [integral_const_mul]
  have hmom : ∫ u in Ioi (0 : ℝ), Real.exp (-u ^ 2 - 2 * t * u) = mom t 0 := by
    unfold mom mw; simp
  rw [hmom]
  have hs2 : Real.sqrt (2 * Real.pi) = Real.sqrt 2 * Real.sqrt Real.pi := Real.sqrt_mul (by norm_num) _
  rw [hs2]
  have hp : 0 < Real.sqrt Real.pi := Real.sqrt_pos.mpr Real.pi_pos
  field_simp
  try ring

/-- Laplace's representation: for t ≥ 0, 1 − erf t = e^{−t²} / (√π (t + ρ_0)). -/
theorem one_sub_erf_eq (t : ℝ) (ht : 0 ≤ t) :
    1 - (ScalarErf.erf t : ℝ) = Real.exp (-t ^ 2) / (Real.sqrt Real.pi * (t + rho t 0)) := by
  have h : (ScalarErf.erf t : ℝ) = 2 * normCdf (Real.sqrt 2 * t) - 1 := rfl
  have h1 := one_sub_normCdf t
  have h2 := mom_zero_eq t ht
  have hr := rho_pos t ht 0
  have hp : 0 < Real.sqrt Real.pi := Real.sqrt_pos.mpr Real.pi_pos
  have : 0 < t + rho t 0 := by linarith
  rw [h]
  have e : 1 - (2 * normCdf (Real.sqrt 2 * t) - 1) = 2 * (1 - normCdf (Real.sqrt 2 * t)) := by ring
  rw [e, h1, h2]
  have hne := this.ne'
  field_simp
  try ring

end TensorEngine.ErfBridge
