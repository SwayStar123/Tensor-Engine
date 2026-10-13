/- The standard normal CDF Φ = `Ops.normCdf` (Mathlib's `cdf (gaussianReal 0 1)`) and density φ = `Ops.normPdf`:
   Φ(x) = ∫_{(−∞, x]} φ, Φ' = φ (`hasDerivAt_normCdf`), Φ strictly increasing with 0 < Φ < 1, Φ(−x) = 1 − Φ(x),
   Φ(0) = 1/2; φ continuous, even, positive, and |x| φ(x) ≤ 1/4. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.OpsReal.Gelu

open MeasureTheory ProbabilityTheory Set

namespace TensorEngine.Gelu

open Ops

/-! ### The density -/

lemma normPdf_pos (x : ℝ) : 0 < normPdf x := by
  unfold normPdf; positivity

lemma normPdf_nonneg (x : ℝ) : 0 ≤ normPdf x := (normPdf_pos x).le

lemma normPdf_neg (x : ℝ) : normPdf (-x) = normPdf x := by
  simp [normPdf]

lemma continuous_normPdf : Continuous normPdf := by
  unfold normPdf; fun_prop

lemma integrable_normPdf : Integrable normPdf := by
  have : normPdf = gaussianPDFReal 0 1 := funext normPdf_eq_gaussianPDFReal
  rw [this]; exact integrable_gaussianPDFReal 0 1

/-- x e^{−x²/2} ≤ e^{−1/2} (from e^{(x² − 1)/2} ≥ 1 + (x² − 1)/2 ≥ x). -/
lemma mul_exp_neg_sq_le (x : ℝ) : x * Real.exp (-x ^ 2 / 2) ≤ Real.exp (-1 / 2) := by
  have h := Real.add_one_le_exp ((x ^ 2 - 1) / 2)
  have hx : x ≤ Real.exp ((x ^ 2 - 1) / 2) := by nlinarith [sq_nonneg (x - 1)]
  have e : Real.exp (-1 / 2) = Real.exp ((x ^ 2 - 1) / 2) * Real.exp (-x ^ 2 / 2) := by
    rw [← Real.exp_add]; ring_nf
  rw [e]
  exact mul_le_mul_of_nonneg_right hx (Real.exp_pos _).le

/-- 2.5 ≤ √(2π) (π > 3.14). -/
lemma sqrt_two_pi_ge : 5 / 2 ≤ Real.sqrt (2 * Real.pi) := by
  rw [show (5 / 2 : ℝ) = Real.sqrt ((5 / 2) ^ 2) by rw [Real.sqrt_sq (by norm_num)]]
  exact Real.sqrt_le_sqrt (by nlinarith [Real.pi_gt_d2])

/-- |x| φ(x) ≤ 1/4 (the maximum, at |x| = 1, is e^{−1/2}/√(2π) ≈ 0.242). -/
lemma abs_mul_normPdf_le (x : ℝ) : |x| * normPdf x ≤ 1 / 4 := by
  have hq : (13 / 8 : ℝ) ≤ Real.exp (1 / 2) := by
    have := Real.quadratic_le_exp_of_nonneg (x := 1 / 2) (by norm_num)
    norm_num at this ⊢; linarith
  have he : Real.exp (-1 / 2) ≤ 8 / 13 := by
    rw [show (-1 / 2 : ℝ) = -(1 / 2) by ring, Real.exp_neg]
    rw [inv_le_comm₀ (Real.exp_pos _) (by norm_num)]
    norm_num; linarith
  have hs := sqrt_two_pi_ge
  have hsp : 0 < Real.sqrt (2 * Real.pi) := by linarith
  have h1 : |x| * Real.exp (-x ^ 2 / 2) ≤ Real.exp (-1 / 2) := by
    have := mul_exp_neg_sq_le |x|
    rwa [sq_abs] at this
  unfold normPdf
  rw [mul_left_comm, ← div_eq_inv_mul, div_le_iff₀ hsp]
  nlinarith

/-! ### The CDF -/

lemma normCdf_eq_integral (x : ℝ) : normCdf x = ∫ t in Iic x, normPdf t := by
  have hm := gaussianReal_apply_eq_integral (μ := 0) (v := 1) one_ne_zero (Iic x)
  have hpdf : normPdf = gaussianPDFReal 0 1 := funext normPdf_eq_gaussianPDFReal
  rw [normCdf, cdf_eq_real, measureReal_def, hm, ENNReal.toReal_ofReal, hpdf]
  exact setIntegral_nonneg measurableSet_Iic fun t _ => gaussianPDFReal_nonneg 0 1 t

lemma normCdf_eq_add (x : ℝ) : normCdf x = normCdf 0 + ∫ t in (0 : ℝ)..x, normPdf t := by
  rw [normCdf_eq_integral, normCdf_eq_integral, ← intervalIntegral.integral_Iic_sub_Iic
    integrable_normPdf.integrableOn integrable_normPdf.integrableOn]
  ring

/-- Φ' = φ. -/
theorem hasDerivAt_normCdf (x : ℝ) : HasDerivAt normCdf (normPdf x) x := by
  have h := (continuous_normPdf.integral_hasStrictDerivAt 0 x).hasDerivAt.const_add (normCdf 0)
  have e : normCdf = fun u => normCdf 0 + ∫ t in (0 : ℝ)..u, normPdf t := funext normCdf_eq_add
  rw [e]; exact h

lemma continuous_normCdf : Continuous normCdf :=
  continuous_iff_continuousAt.mpr fun x => (hasDerivAt_normCdf x).continuousAt

lemma differentiable_normCdf : Differentiable ℝ normCdf := fun x => (hasDerivAt_normCdf x).differentiableAt

lemma measurable_normCdf : Measurable normCdf := continuous_normCdf.measurable

lemma strictMono_normCdf : StrictMono normCdf :=
  strictMono_of_hasDerivAt_pos hasDerivAt_normCdf normPdf_pos

lemma normCdf_nonneg (x : ℝ) : 0 ≤ normCdf x := cdf_nonneg _ x

lemma normCdf_le_one (x : ℝ) : normCdf x ≤ 1 := cdf_le_one _ x

lemma normCdf_pos (x : ℝ) : 0 < normCdf x :=
  lt_of_le_of_lt (normCdf_nonneg (x - 1)) (strictMono_normCdf (by linarith))

lemma normCdf_lt_one (x : ℝ) : normCdf x < 1 :=
  lt_of_lt_of_le (strictMono_normCdf (by linarith : x < x + 1)) (normCdf_le_one (x + 1))

lemma tendsto_normCdf_atTop : Filter.Tendsto normCdf Filter.atTop (nhds 1) := tendsto_cdf_atTop _

lemma tendsto_normCdf_atBot : Filter.Tendsto normCdf Filter.atBot (nhds 0) := tendsto_cdf_atBot _

/-- Φ(x) + Φ(−x) = 1 (its derivative φ(x) − φ(−x) vanishes, and the limit at +∞ is 1 + 0). -/
theorem normCdf_add_neg (x : ℝ) : normCdf x + normCdf (-x) = 1 := by
  set g : ℝ → ℝ := fun u => normCdf u + normCdf (-u) with hg
  have hd : ∀ u, HasDerivAt g 0 u := by
    intro u
    have h1 := hasDerivAt_normCdf u
    have h2 := (hasDerivAt_normCdf (-u)).comp u (hasDerivAt_neg u)
    convert h1.add h2 using 1
    · rw [hg]; rfl
    · rw [normPdf_neg]; ring
  have hconst : ∀ u, g u = g x := fun u =>
    is_const_of_deriv_eq_zero (fun w => (hd w).differentiableAt) (fun w => (hd w).deriv) u x
  have hlim : Filter.Tendsto g Filter.atTop (nhds (1 + 0)) :=
    tendsto_normCdf_atTop.add (tendsto_normCdf_atBot.comp Filter.tendsto_neg_atTop_atBot)
  have hlim' : Filter.Tendsto g Filter.atTop (nhds (g x)) := by
    have : g = fun _ => g x := funext hconst
    rw [this]; exact tendsto_const_nhds
  have := tendsto_nhds_unique hlim' hlim
  simpa [hg] using this

lemma normCdf_neg (x : ℝ) : normCdf (-x) = 1 - normCdf x := by
  linarith [normCdf_add_neg x]

lemma normCdf_zero : normCdf 0 = 1 / 2 := by
  have := normCdf_add_neg 0
  rw [neg_zero] at this; linarith

lemma one_half_le_normCdf {x : ℝ} (hx : 0 ≤ x) : 1 / 2 ≤ normCdf x := by
  rw [← normCdf_zero]; exact strictMono_normCdf.monotone hx

end TensorEngine.Gelu
