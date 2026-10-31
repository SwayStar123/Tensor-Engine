/- From tail constants to a width: P(X ∉ [x*/F², F² x*]) ≤ δ (`rate_to_width`, from `CvR`), the same window from a
   mean-square bound (Chebyshev for lower integrals, X a.e. measurable), and Minkowski for the mean-square
   rates of finitely many inputs. -/
import Mathlib.MeasureTheory.Function.LpSeminorm.TriangleInequality
import Mathlib.MeasureTheory.Function.LpSeminorm.SMul
import Mathlib.MeasureTheory.Integral.Lebesgue.Markov
import TensorEngine.Proofs.RatesGeneral.Defs

open MeasureTheory

noncomputable section

namespace TensorEngine.RatesGen

/-- Outside [x*/F², F² x*] the deviation is at least the nearer edge's distance x*(1 − F⁻²). -/
lemma window_dev {xs F x : ℝ} (hxs : 0 < xs) (hF : 1 < F) (h : x < xs / F ^ 2 ∨ F ^ 2 * xs < x) :
    xs * (1 - 1 / F ^ 2) ≤ |x - xs| := by
  have hF2 : 1 < F ^ 2 := one_lt_pow₀ hF two_ne_zero
  have hpos : 0 < F ^ 2 := by linarith
  have hr : 0 ≤ 1 / F ^ 2 := by positivity
  have hr1 : 1 / F ^ 2 ≤ 1 := by rw [div_le_one hpos]; exact hF2.le
  rcases h with h | h
  · have : xs / F ^ 2 = xs * (1 / F ^ 2) := by ring
    rw [abs_sub_comm]
    refine le_trans ?_ (le_abs_self _)
    nlinarith
  · have e : 1 - 1 / F ^ 2 = (F ^ 2 - 1) * (1 / F ^ 2) := by field_simp
    refine le_trans ?_ (le_abs_self _)
    rw [e]
    nlinarith [mul_pos hxs (sub_pos.2 hF2), mul_nonneg hxs.le (mul_nonneg (sub_pos.2 hF2).le (sub_nonneg.2 hr1))]

/-- **Tail constants to width.** From P(|X_n − x*| ≥ t) ≤ A/(n t²) + B/n, every n ≥ `widthMin` has
    P(X_n < x*/F² ∨ X_n > F² x*) ≤ δ. -/
theorem rate_to_width {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n)) (X : ∀ n, Ω n → ℝ)
    (xs : ℝ) (r : RC) (F δ : ℝ) (h : CvR μ X xs r) (hxs : 0 < xs) (hF : 1 < F) (hδ : 0 < δ) :
    ∀ n : ℕ, 1 ≤ n → widthMin r xs F δ ≤ n →
      μ n {ω | X n ω < xs / F ^ 2 ∨ F ^ 2 * xs < X n ω} ≤ ENNReal.ofReal δ := by
  intro n hn hw
  have hF2 : 1 < F ^ 2 := one_lt_pow₀ hF two_ne_zero
  have ht : 0 < xs * (1 - 1 / F ^ 2) := by
    have : 1 / F ^ 2 < 1 := by rw [div_lt_one (by linarith)]; exact hF2
    exact mul_pos hxs (by linarith)
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  refine (measure_mono fun ω hω => window_dev hxs hF hω).trans ((h n hn _ ht).trans (ENNReal.ofReal_le_ofReal ?_))
  unfold widthMin at hw
  rw [div_le_iff₀ hδ] at hw
  have e : r.A / (n * (xs * (1 - 1 / F ^ 2)) ^ 2) + r.B / n = (r.A / (xs * (1 - 1 / F ^ 2)) ^ 2 + r.B) / n := by
    field_simp
  rw [e, div_le_iff₀ hn0]
  linarith

/-- **Mean square to width.** From E(X − x*)² ≤ M/n (lower integral; X a.e. measurable, for Chebyshev) the same
    window has probability at most M / (n (x*(1 − F⁻²))²). -/
theorem mse_to_width {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (X : Ω → ℝ) (hX : AEMeasurable X μ)
    (xs F M : ℝ) (n : ℕ) (hxs : 0 < xs) (hF : 1 < F)
    (h : ∫⁻ ω, ENNReal.ofReal ((X ω - xs) ^ 2) ∂μ ≤ ENNReal.ofReal (M / n)) :
    μ {ω | X ω < xs / F ^ 2 ∨ F ^ 2 * xs < X ω} ≤ ENNReal.ofReal (M / (n * (xs * (1 - 1 / F ^ 2)) ^ 2)) := by
  have hF2 : 1 < F ^ 2 := one_lt_pow₀ hF two_ne_zero
  have ht : 0 < xs * (1 - 1 / F ^ 2) := by
    have : 1 / F ^ 2 < 1 := by rw [div_lt_one (by linarith)]; exact hF2
    exact mul_pos hxs (by linarith)
  have ht2 : 0 < (xs * (1 - 1 / F ^ 2)) ^ 2 := by positivity
  have hm : AEMeasurable (fun ω => ENNReal.ofReal ((X ω - xs) ^ 2)) μ :=
    (((hX.sub_const xs).pow_const 2).ennreal_ofReal)
  refine (measure_mono (t := {ω | ENNReal.ofReal ((xs * (1 - 1 / F ^ 2)) ^ 2) ≤ ENNReal.ofReal ((X ω - xs) ^ 2)})
    fun ω hω => ?_).trans ((meas_ge_le_lintegral_div hm (ENNReal.ofReal_pos.2 ht2).ne' ENNReal.ofReal_ne_top).trans ?_)
  · exact ENNReal.ofReal_le_ofReal
      (by rw [← sq_abs (X ω - xs)]; exact pow_le_pow_left₀ ht.le (window_dev hxs hF hω) 2)
  · rw [← div_div, ENNReal.ofReal_div_of_pos ht2]
    exact ENNReal.div_le_div_right h _

/-- E f² (lower integral) is the squared L² norm of an a.e. measurable f. -/
lemma lintegral_sq_eq {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) {f : Ω → ℝ} (hf : AEMeasurable f μ) :
    ∫⁻ ω, ENNReal.ofReal (f ω ^ 2) ∂μ = eLpNorm f 2 μ ^ 2 := by
  have := eLpNorm_nnreal_pow_eq_lintegral (μ := μ) (f := f) (p := 2) two_ne_zero hf.aestronglyMeasurable
  simp only [NNReal.coe_ofNat, ENNReal.rpow_ofNat, ENNReal.coe_ofNat] at this
  rw [this]
  refine lintegral_congr fun ω => ?_
  rw [Real.enorm_eq_ofReal_abs, ← ENNReal.ofReal_pow (abs_nonneg _), sq_abs]

/-- E f² ≤ B gives ‖f‖₂ ≤ √B. -/
lemma eLpNorm_le_sqrt {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) {f : Ω → ℝ} (hf : AEMeasurable f μ) {B : ℝ}
    (h : ∫⁻ ω, ENNReal.ofReal (f ω ^ 2) ∂μ ≤ ENNReal.ofReal B) : eLpNorm f 2 μ ≤ ENNReal.ofReal (Real.sqrt B) := by
  rw [lintegral_sq_eq μ hf] at h
  rcases lt_or_ge B 0 with hB | hB
  · rw [ENNReal.ofReal_of_nonpos hB.le, nonpos_iff_eq_zero, pow_eq_zero_iff two_ne_zero] at h
    rw [h]
    exact zero_le
  · refine (ENNReal.pow_le_pow_left_iff two_ne_zero).1 (h.trans_eq ?_)
    rw [← ENNReal.ofReal_pow (Real.sqrt_nonneg _), Real.sq_sqrt hB]

/-- **Minkowski for mean-square rates.** If E(X_a − x_a)² ≤ M_a/n (lower integrals, X_a a.e. measurable) and
    w_a ≥ 0 then E(Σ w_a X_a − Σ w_a x_a)² ≤ (Σ w_a √(M_a/n))². -/
theorem mse_minkowski {Ω ι : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (s : Finset ι) (X : ι → Ω → ℝ)
    (hX : ∀ a ∈ s, AEMeasurable (X a) μ) (x M w : ι → ℝ) (n : ℕ) (hw : ∀ a ∈ s, 0 ≤ w a)
    (h : ∀ a ∈ s, ∫⁻ ω, ENNReal.ofReal ((X a ω - x a) ^ 2) ∂μ ≤ ENNReal.ofReal (M a / n)) :
    ∫⁻ ω, ENNReal.ofReal ((∑ a ∈ s, w a * X a ω - ∑ a ∈ s, w a * x a) ^ 2) ∂μ
      ≤ ENNReal.ofReal ((∑ a ∈ s, w a * Real.sqrt (M a / n)) ^ 2) := by
  have hsum : ∀ ω, ∑ a ∈ s, w a * X a ω - ∑ a ∈ s, w a * x a = (∑ a ∈ s, fun ω => w a * (X a ω - x a)) ω := by
    intro ω
    simp [Finset.sum_apply, mul_sub, Finset.sum_sub_distrib]
  have hm : AEMeasurable (∑ a ∈ s, fun ω => w a * (X a ω - x a)) μ :=
    Finset.aemeasurable_sum s fun a ha => ((hX a ha).sub_const _).const_mul _
  simp_rw [hsum]
  rw [lintegral_sq_eq μ hm]
  have hb : eLpNorm (∑ a ∈ s, fun ω => w a * (X a ω - x a)) 2 μ ≤ ENNReal.ofReal (∑ a ∈ s, w a * Real.sqrt (M a / n)) := by
    refine (eLpNorm_sum_le (by norm_num)).trans ?_
    rw [ENNReal.ofReal_sum_of_nonneg fun a ha => mul_nonneg (hw a ha) (Real.sqrt_nonneg _)]
    refine Finset.sum_le_sum fun a ha => ?_
    have e : (fun ω => w a * (X a ω - x a)) = w a • fun ω => X a ω - x a := rfl
    rw [e, eLpNorm_const_smul, Real.enorm_eq_ofReal_abs, abs_of_nonneg (hw a ha), ENNReal.ofReal_mul (hw a ha)]
    exact mul_le_mul_right (eLpNorm_le_sqrt μ ((hX a ha).sub_const _) (h a ha)) _
  calc _ ≤ ENNReal.ofReal (∑ a ∈ s, w a * Real.sqrt (M a / n)) ^ 2 := pow_le_pow_left' hb 2
    _ = _ := by
      rw [ENNReal.ofReal_pow (Finset.sum_nonneg fun a ha => mul_nonneg (hw a ha) (Real.sqrt_nonneg _))]

end TensorEngine.RatesGen
