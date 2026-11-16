/- Subquadratic-exponential Gaussian moments (P76 (6.2)–(6.4), gap G5a, Theorem B).

   Y_β(a) = (1 − β/2) a (2aβ)^{β/(2−β)} satisfies a t^β ≤ t²/4 + Y_β(a) (`mul_rpow_le_youngY`, weighted AM–GM with
   weights β/2, 1 − β/2), so |x|^j e^{a|x|^β} ≤ e^{Y_β(a)}|x|^j e^{x²/4} and M_j(a, β) = E|N|^j e^{a|N|^β} is finite
   (`integrable_subquad`). -/
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.MeasureTheory.Order.Group.Lattice
import Mathlib.Probability.Distributions.Gaussian.Real

open MeasureTheory ProbabilityTheory Real Filter

noncomputable section

namespace TensorEngine.Programs.Measurable

/-- Y_β(a) = (1 − β/2) a (2aβ)^{β/(2−β)} (6.2). -/
def youngY (β a : ℝ) : ℝ := (1 - β / 2) * a * (2 * a * β) ^ (β / (2 - β))

lemma youngY_nonneg {β a : ℝ} (hβ0 : 0 ≤ β) (hβ2 : β < 2) (ha : 0 ≤ a) : 0 ≤ youngY β a :=
  mul_nonneg (mul_nonneg (by linarith) ha) (rpow_nonneg (by positivity) _)

/-- P76 (6.3): a t^β ≤ t²/4 + Y_β(a) for a, t ≥ 0 and 0 < β < 2. -/
theorem mul_rpow_le_youngY {β a t : ℝ} (hβ0 : 0 < β) (hβ2 : β < 2) (ha : 0 ≤ a) (ht : 0 ≤ t) :
    a * t ^ β ≤ t ^ 2 / 4 + youngY β a := by
  have hY := youngY_nonneg hβ0.le hβ2 ha
  rcases ha.eq_or_lt with rfl | ha
  · simp only [zero_mul]
    positivity
  rcases ht.eq_or_lt with rfl | ht
  · rw [zero_rpow hβ0.ne', mul_zero]
    positivity
  have h2β : 0 < 2 - β := by linarith
  set u := 2 * a * β
  have hu : 0 < u := by positivity
  set p₁ := t ^ 2 / (2 * β)
  set p₂ := a * u ^ (β / (2 - β))
  have hp₁ : 0 < p₁ := by positivity
  have hp₂ : 0 < p₂ := by positivity
  have hAM := geom_mean_le_arith_mean2_weighted (w₁ := β / 2) (w₂ := 1 - β / 2) (by positivity)
    (by linarith) hp₁.le hp₂.le (by ring)
  have hlhs : p₁ ^ (β / 2) * p₂ ^ (1 - β / 2) = a * t ^ β := by
    rw [rpow_def_of_pos hp₁, rpow_def_of_pos hp₂, ← exp_add, rpow_def_of_pos ht, ← exp_log ha, ← exp_add]
    congr 1
    have hlu : log u = log 2 + log a + log β := by
      simp only [u]
      rw [log_mul (by positivity) hβ0.ne', log_mul (by norm_num) ha.ne']
    simp only [p₁, p₂]
    rw [log_div (by positivity) (by positivity), log_mul ha.ne' (by positivity), log_rpow hu, log_pow,
      log_mul (by norm_num) hβ0.ne', hlu]
    field_simp
    ring
  have hrhs : β / 2 * p₁ + (1 - β / 2) * p₂ = t ^ 2 / 4 + youngY β a := by
    simp only [p₁, p₂, u, youngY]
    field_simp
    ring
  linarith

lemma hexp_split (x : ℝ) : exp (-(1 / 4) * x ^ 2) = exp (-(x ^ 2 / 2)) * exp (x ^ 2 / 4) := by
  rw [← exp_add]
  ring_nf

lemma gaussianPDFReal_zero_one (x : ℝ) : gaussianPDFReal 0 1 x = (√(2 * π))⁻¹ * exp (-(x ^ 2 / 2)) := by
  simp [gaussianPDFReal, neg_div]

/-- E|N|^j e^{N²/4} < ∞. -/
lemma integrable_abs_pow_mul_exp_sq (j : ℕ) :
    Integrable (fun x : ℝ => |x| ^ j * exp (x ^ 2 / 4)) (gaussianReal 0 1) := by
  have hL : Integrable fun x : ℝ => gaussianPDFReal 0 1 x * (|x| ^ j * exp (x ^ 2 / 4)) := by
    have h := ((integrable_rpow_mul_exp_neg_mul_sq (b := 1 / 4) (by norm_num) (s := j)
      (by linarith [(Nat.cast_nonneg j : (0 : ℝ) ≤ j)])).norm).const_mul (√(2 * π))⁻¹
    refine h.congr (Eventually.of_forall fun x => ?_)
    simp only [Real.norm_eq_abs, rpow_natCast, abs_mul, abs_pow, abs_of_pos (exp_pos _), gaussianPDFReal_zero_one]
    rw [hexp_split]
    ring
  rw [gaussianReal_of_var_ne_zero 0 one_ne_zero,
    integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF 0 1)
      (Eventually.of_forall fun _ => gaussianPDF_lt_top)]
  simpa [toReal_gaussianPDF, smul_eq_mul] using hL

/-- M_j(a, β) = E|N|^j e^{a|N|^β}. -/
def subquadM (j : ℕ) (a β : ℝ) : ℝ := ∫ x, |x| ^ j * exp (a * |x| ^ β) ∂gaussianReal 0 1

/-- |x|^j e^{a|x|^β} ≤ e^{Y_β(a)} |x|^j e^{x²/4}, by (6.3). -/
lemma abs_pow_mul_exp_rpow_le (j : ℕ) {a β : ℝ} (ha : 0 ≤ a) (hβ0 : 0 < β) (hβ2 : β < 2) (x : ℝ) :
    |x| ^ j * exp (a * |x| ^ β) ≤ exp (youngY β a) * (|x| ^ j * exp (x ^ 2 / 4)) := by
  have h := mul_rpow_le_youngY hβ0 hβ2 ha (abs_nonneg x)
  rw [sq_abs] at h
  calc |x| ^ j * exp (a * |x| ^ β) ≤ |x| ^ j * exp (x ^ 2 / 4 + youngY β a) := by gcongr
    _ = exp (youngY β a) * (|x| ^ j * exp (x ^ 2 / 4)) := by
        rw [exp_add]
        ring

lemma integrable_subquad (j : ℕ) {a β : ℝ} (ha : 0 ≤ a) (hβ0 : 0 < β) (hβ2 : β < 2) :
    Integrable (fun x : ℝ => |x| ^ j * exp (a * |x| ^ β)) (gaussianReal 0 1) :=
  Integrable.mono' ((integrable_abs_pow_mul_exp_sq j).const_mul _) (by fun_prop)
    (Eventually.of_forall fun x => by
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      exact abs_pow_mul_exp_rpow_le j ha hβ0 hβ2 x)

end TensorEngine.Programs.Measurable
