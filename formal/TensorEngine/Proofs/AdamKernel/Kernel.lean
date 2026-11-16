/- damped_derivative_kernel and damped_sign_mixture: the damped derivative's half-line form and bounds, and the damped sign as a sign mixture (P85 (3.12)). -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Independence.Basic
import Mathlib.Basic.Real.Sign
import Mathlib.MeasureTheory.Integral.IntegralEqImproper
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.MeasureTheory.Measure.Lebesgue.Integral
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace AdamKernel

open Set Filter
open scoped Topology NNReal

set_option backward.isDefEq.respectTransparency false in
private lemma damped_rational_tail (e a : ℝ) (he : 0 < e) (ha : 0 ≤ a) :
    IntegrableOn (fun x => e / (x + e) ^ 2) (Ioi a) ∧
      (∫ x in Ioi a, e / (x + e) ^ 2) = e / (a + e) := by
  have hd : ∀ x ∈ Ici a,
      HasDerivAt (fun y : ℝ => -e / (y + e)) (e / (x + e) ^ 2) x := by
    intro x hx
    have hden : x + e ≠ 0 := ne_of_gt (add_pos_of_nonneg_of_pos (le_trans ha hx) he)
    simpa only [zero_mul, mul_one, zero_sub, neg_neg] using
      (hasDerivAt_const x (-e)).fun_div ((hasDerivAt_id' x).add_const e) hden
  have hl : Tendsto (fun x : ℝ => -e / (x + e)) atTop (𝓝 0) := by
    have hi : Tendsto (fun x : ℝ => (x + e)⁻¹) atTop (𝓝 0) :=
      tendsto_inv_atTop_zero.comp (tendsto_atTop_add_const_right atTop e tendsto_id)
    simpa only [div_eq_mul_inv, mul_zero] using hi.const_mul (-e)
  have hn : ∀ x ∈ Ioi a, 0 ≤ e / (x + e) ^ 2 := by
    intro x hx
    positivity
  have hi := integrableOn_Ioi_deriv_of_nonneg' hd hn hl
  refine ⟨hi, ?_⟩
  simpa only [zero_sub, neg_div, neg_neg] using
    integral_Ioi_of_hasDerivAt_of_tendsto' hd hi hl

private lemma damped_rational_le (e x : ℝ) (he : 0 < e) (hx : 0 ≤ x) :
    e / (x + e) ^ 2 ≤ 1 / e := by
  have hd : 0 < (x + e) ^ 2 := by positivity
  apply (div_le_div_iff₀ hd he).2
  nlinarith [mul_nonneg hx he.le, sq_nonneg x]

private lemma standardGaussian_abs (x : ℝ) :
    gaussianPDFReal 0 1 |x| = gaussianPDFReal 0 1 x := by
  simp only [gaussianPDFReal, sub_zero, sq_abs]

private lemma standardGaussian_le_at_zero (x : ℝ) :
    gaussianPDFReal 0 1 x ≤ gaussianPDFReal 0 1 0 := by
  have he : Real.exp (-x ^ 2 / 2) ≤ 1 :=
    Real.exp_le_one_iff.mpr (by nlinarith [sq_nonneg x])
  have h := mul_le_mul_of_nonneg_left he
    (show 0 ≤ (Real.sqrt (2 * Real.pi))⁻¹ by positivity)
  simpa only [gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero,
    zero_pow (by decide : (2 : ℕ) ≠ 0), neg_zero, zero_div, Real.exp_zero] using h

private lemma standardGaussian_half :
    (∫ x in Ioi (0 : ℝ), gaussianPDFReal 0 1 x) = 1 / 2 := by
  have h := integral_comp_abs (f := gaussianPDFReal 0 1)
  simp only [standardGaussian_abs] at h
  rw [integral_gaussianPDFReal_eq_one 0 (v := 1) (by norm_num)] at h
  linarith

theorem damped_derivative_kernel :
  ∀ v ε : ℝ, 0 < v → 0 < ε →
    let e : ℝ := ε / Real.sqrt v
    let Ke : ℝ := ∫ x in Set.Ioi 0, 2 * e / (x + e) ^ 2 * gaussianPDFReal 0 1 x
    ∫ z, ε / (Real.sqrt v * |z| + ε) ^ 2 ∂(gaussianReal 0 1) = Ke / Real.sqrt v ∧
      0 ≤ Ke ∧ Ke ≤ 2 * gaussianPDFReal 0 1 0 ∧ Ke ≤ 1 / e := by
  intro v ε hv hε e Ke
  have hs : 0 < Real.sqrt v := Real.sqrt_pos.mpr hv
  have he : 0 < e := div_pos hε hs
  have hεe : ε = Real.sqrt v * e := by
    dsimp only [e]
    exact (mul_div_cancel₀ ε hs.ne').symm
  have hbound (x : ℝ) (hx : 0 ≤ x) :
      2 * e / (x + e) ^ 2 * gaussianPDFReal 0 1 x ≤
        (2 / e) * gaussianPDFReal 0 1 x := by
    have h := mul_le_mul_of_nonneg_right (damped_rational_le e x he hx)
      (gaussianPDFReal_nonneg 0 1 x)
    calc
      _ = 2 * ((e / (x + e) ^ 2) * gaussianPDFReal 0 1 x) := by ring
      _ ≤ 2 * ((1 / e) * gaussianPDFReal 0 1 x) :=
        mul_le_mul_of_nonneg_left h (by norm_num)
      _ = (2 / e) * gaussianPDFReal 0 1 x := by ring
  have hφ : IntegrableOn (fun x => (2 / e) * gaussianPDFReal 0 1 x) (Ioi 0) :=
    ((integrable_gaussianPDFReal 0 1).const_mul (2 / e)).integrableOn
  have hi : IntegrableOn
      (fun x => 2 * e / (x + e) ^ 2 * gaussianPDFReal 0 1 x) (Ioi 0) := by
    refine Integrable.mono_nonneg hφ
      (by fun_prop)
      (ae_of_all _ (fun x => mul_nonneg (by positivity) (gaussianPDFReal_nonneg 0 1 x))) ?_
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with x hx
    exact hbound x hx.le
  have hq := damped_rational_tail e 0 he le_rfl
  have hscale (x : ℝ) (hx : 0 ≤ x) :
      ε / (Real.sqrt v * x + ε) ^ 2 * gaussianPDFReal 0 1 x =
        (2 * e / (x + e) ^ 2 * gaussianPDFReal 0 1 x) / (2 * Real.sqrt v) := by
    have hd : Real.sqrt v * x + ε ≠ 0 := by positivity
    have hd' : x + e ≠ 0 := by positivity
    field_simp [hd, hd', hs.ne']
    rw [hεe]
    ring
  refine ⟨?_, ?_, ?_, ?_⟩
  · calc
      (∫ z, ε / (Real.sqrt v * |z| + ε) ^ 2 ∂(gaussianReal 0 1)) =
          ∫ z, gaussianPDFReal 0 1 z * (ε / (Real.sqrt v * |z| + ε) ^ 2) := by
            exact integral_gaussianReal_eq_integral_smul (by norm_num : (1 : ℝ≥0) ≠ 0)
      _ = ∫ z, ε / (Real.sqrt v * |z| + ε) ^ 2 * gaussianPDFReal 0 1 |z| := by
        apply integral_congr_ae
        refine ae_of_all _ (fun z => ?_)
        change gaussianPDFReal 0 1 z * (ε / (Real.sqrt v * |z| + ε) ^ 2) =
          ε / (Real.sqrt v * |z| + ε) ^ 2 * gaussianPDFReal 0 1 |z|
        rw [standardGaussian_abs, mul_comm]
      _ = 2 * ∫ x in Ioi 0, ε / (Real.sqrt v * x + ε) ^ 2 * gaussianPDFReal 0 1 x :=
        integral_comp_abs (f := fun x : ℝ =>
          ε / (Real.sqrt v * x + ε) ^ 2 * gaussianPDFReal 0 1 x)
      _ = 2 * ∫ x in Ioi 0,
          (2 * e / (x + e) ^ 2 * gaussianPDFReal 0 1 x) / (2 * Real.sqrt v) := by
        congr 1
        apply setIntegral_congr_fun measurableSet_Ioi
        intro x hx
        exact hscale x hx.le
      _ = Ke / Real.sqrt v := by
        rw [integral_div]
        change 2 * (Ke / (2 * Real.sqrt v)) = Ke / Real.sqrt v
        ring
  · exact setIntegral_nonneg measurableSet_Ioi
      (fun x hx => mul_nonneg (by positivity) (gaussianPDFReal_nonneg 0 1 x))
  · change (∫ x in Ioi 0, 2 * e / (x + e) ^ 2 * gaussianPDFReal 0 1 x) ≤ _
    calc
      _ ≤ ∫ x in Ioi 0, (2 * gaussianPDFReal 0 1 0) * (e / (x + e) ^ 2) := by
        apply setIntegral_mono_on hi (Integrable.const_mul hq.1 (2 * gaussianPDFReal 0 1 0))
          measurableSet_Ioi
        intro x hx
        have h := mul_le_mul_of_nonneg_left (standardGaussian_le_at_zero x)
          (show 0 ≤ e / (x + e) ^ 2 by positivity)
        calc
          _ = 2 * ((e / (x + e) ^ 2) * gaussianPDFReal 0 1 x) := by ring
          _ ≤ 2 * ((e / (x + e) ^ 2) * gaussianPDFReal 0 1 0) :=
            mul_le_mul_of_nonneg_left h (by norm_num)
          _ = (2 * gaussianPDFReal 0 1 0) * (e / (x + e) ^ 2) := by ring
      _ = 2 * gaussianPDFReal 0 1 0 := by
        rw [integral_const_mul, hq.2]
        simp only [zero_add, div_self he.ne', mul_one]
  · change (∫ x in Ioi 0, 2 * e / (x + e) ^ 2 * gaussianPDFReal 0 1 x) ≤ _
    calc
      _ ≤ ∫ x in Ioi 0, (2 / e) * gaussianPDFReal 0 1 x := by
        apply setIntegral_mono_on hi hφ measurableSet_Ioi
        intro x hx
        exact hbound x hx.le
      _ = 1 / e := by
        rw [integral_const_mul, standardGaussian_half]
        ring

private lemma damped_noise_mass (η : ℝ) (hη : 0 < η) :
    (∫ n, η / (2 * (η + |n|) ^ 2)) = 1 := by
  calc
    (∫ n, η / (2 * (η + |n|) ^ 2)) = ∫ n, (η / (|n| + η) ^ 2) / 2 := by
      apply integral_congr_ae
      refine ae_of_all _ (fun n => ?_)
      change η / (2 * (η + |n|) ^ 2) = (η / (|n| + η) ^ 2) / 2
      rw [add_comm η |n|, div_mul_eq_div_div_swap]
    _ = 2 * ∫ x in Ioi 0, (η / (x + η) ^ 2) / 2 :=
      integral_comp_abs (f := fun x : ℝ => (η / (x + η) ^ 2) / 2)
    _ = 1 := by
      rw [integral_div, (damped_rational_tail η 0 hη le_rfl).2]
      simp only [zero_add, div_self hη.ne']
      norm_num

private lemma damped_noise_tail (η a : ℝ) (hη : 0 < η) (ha : 0 ≤ a) :
    (∫ n in Ioi a, η / (2 * (η + |n|) ^ 2)) = η / (2 * (η + a)) := by
  calc
    (∫ n in Ioi a, η / (2 * (η + |n|) ^ 2)) =
        ∫ n in Ioi a, (η / (n + η) ^ 2) / 2 := by
      apply setIntegral_congr_fun measurableSet_Ioi
      intro n hn
      change η / (2 * (η + |n|) ^ 2) = (η / (n + η) ^ 2) / 2
      rw [abs_of_nonneg (le_trans ha hn.le), add_comm η n, div_mul_eq_div_div_swap]
    _ = (η / (a + η)) / 2 := by
      rw [integral_div, (damped_rational_tail η a hη ha).2]
    _ = η / (2 * (η + a)) := by
      rw [add_comm η a, div_mul_eq_div_div_swap]

private lemma sign_mixture_split (w : ℝ → ℝ) (hw : Integrable w) (t : ℝ) :
    (∫ n, Real.sign (t + n) * w n) =
      (∫ n in Ioi (-t), w n) - ∫ n in Iic (-t), w n := by
  have hm : Measurable (fun n : ℝ => Real.sign (t + n)) := by
    unfold Real.sign
    exact Measurable.ite
      (measurableSet_lt (measurable_const.add measurable_id) measurable_const)
      measurable_const
      (Measurable.ite
        (measurableSet_lt measurable_const (measurable_const.add measurable_id))
        measurable_const measurable_const)
  have hs : Integrable (fun n => Real.sign (t + n) * w n) := by
    refine hw.bdd_mul hm.aestronglyMeasurable (c := 1) ?_
    refine ae_of_all _ (fun n => ?_)
    rcases Real.sign_apply_eq (t + n) with h | h | h
    · rw [h]
      norm_num
    · rw [h]
      norm_num
    · rw [h]
      norm_num
  have hl : (∫ n in Iic (-t), Real.sign (t + n) * w n) =
      -(∫ n in Iic (-t), w n) := by
    rw [integral_Iic_eq_integral_Iio, integral_Iic_eq_integral_Iio, ← integral_neg]
    apply setIntegral_congr_fun measurableSet_Iio
    intro n hn
    change Real.sign (t + n) * w n = -w n
    have hn' : n < -t := hn
    rw [Real.sign_of_neg (by linarith [hn'] : t + n < 0)]
    ring
  have hr : (∫ n in Ioi (-t), Real.sign (t + n) * w n) =
      ∫ n in Ioi (-t), w n := by
    apply setIntegral_congr_fun measurableSet_Ioi
    intro n hn
    change Real.sign (t + n) * w n = w n
    have hn' : -t < n := hn
    rw [Real.sign_of_pos (by linarith [hn'] : 0 < t + n), one_mul]
  rw [← intervalIntegral.integral_Iic_add_Ioi (b := -t) hs.integrableOn hs.integrableOn,
    hl, hr]
  ring

theorem damped_sign_mixture :
  ∀ η t : ℝ, 0 < η →
    (∫ n, η / (2 * (η + |n|) ^ 2) = 1) ∧
      ∫ n, Real.sign (t + n) * (η / (2 * (η + |n|) ^ 2)) = t / (|t| + η) := by
  intro η t hη
  let w : ℝ → ℝ := fun n => η / (2 * (η + |n|) ^ 2)
  have hm : (∫ n, w n) = 1 := damped_noise_mass η hη
  have hw : Integrable w := Integrable.of_integral_ne_zero (by
    rw [hm]
    norm_num)
  have hlower (a : ℝ) : (∫ n in Iic (-a), w n) = ∫ n in Ioi a, w n := by
    calc
      (∫ n in Iic (-a), w n) = ∫ n in Iic (-a), w (-n) := by
        apply setIntegral_congr_fun measurableSet_Iic
        intro n hn
        simp only [w, abs_neg]
      _ = ∫ n in Ioi a, w n := by
        simpa only [neg_neg] using integral_comp_neg_Iic (-a) w
  refine ⟨hm, ?_⟩
  change (∫ n, Real.sign (t + n) * w n) = t / (|t| + η)
  rw [sign_mixture_split w hw t]
  have hmass : (∫ n in Iic (-t), w n) + (∫ n in Ioi (-t), w n) = 1 := by
    rw [intervalIntegral.integral_Iic_add_Ioi (b := -t) hw.integrableOn hw.integrableOn, hm]
  by_cases ht : 0 ≤ t
  · have hl : (∫ n in Iic (-t), w n) = η / (2 * (η + t)) :=
      (hlower t).trans (damped_noise_tail η t hη ht)
    have hr : (∫ n in Ioi (-t), w n) = 1 - η / (2 * (η + t)) := by
      rw [hl] at hmass
      linarith
    rw [hl, hr, abs_of_nonneg ht]
    have hd : η + t ≠ 0 := by positivity
    have hd' : t + η ≠ 0 := by positivity
    field_simp [hd, hd']
    ring
  · have ht' : t < 0 := lt_of_not_ge ht
    have hnt : 0 < -t := by linarith [ht']
    have hr : (∫ n in Ioi (-t), w n) = η / (2 * (η + -t)) :=
      damped_noise_tail η (-t) hη (by linarith)
    have hl : (∫ n in Iic (-t), w n) = 1 - η / (2 * (η + -t)) := by
      rw [hr] at hmass
      linarith
    rw [hr, hl, abs_of_neg ht']
    have hd : η + -t ≠ 0 := ne_of_gt (add_pos hη hnt)
    have hd' : -t + η ≠ 0 := ne_of_gt (add_pos hnt hη)
    field_simp [hd, hd']
    ring

end AdamKernel
end TensorEngine
