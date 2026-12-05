/- bounded_decay's executed backward (`Ops.boundedDecayVjp`) bounded below over an O(1) input: it factors through dy,
   and φ'(x)² ≥ c (1 − x²/4) pointwise (on |x| ≤ 2 the gate is below its cap), hence in mean square over any law in
   L². -/
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import Mathlib.MeasureTheory.Function.L2Space
import TensorEngine.OpsReal.Gates
import TensorEngine.Proofs.ActLower.Compose

open MeasureTheory ProbabilityTheory

namespace TensorEngine.ActLower

open Ops

lemma boundedDecayVjp_eq_mul (dy x : ℝ) : boundedDecayVjp dy x = dy * boundedDecayVjp 1 x := by
  simp only [boundedDecayVjp_real]
  split_ifs <;> ring

lemma measurable_boundedDecayVjp_one : Measurable fun x : ℝ => boundedDecayVjp 1 x := by
  have hσ : Measurable Real.sigmoid := continuous_sigmoid.measurable
  have he : Measurable fun x : ℝ => Real.exp (-5 * Real.sigmoid x) :=
    Real.measurable_exp.comp (measurable_const.mul hσ)
  have hc : Measurable fun x : ℝ => if Real.exp (-5 * Real.sigmoid x) < 1 - 1 / 16777216 then (1 : ℝ)
      else if 1 - 1 / 16777216 < Real.exp (-5 * Real.sigmoid x) then 0 else 1 / 2 :=
    Measurable.ite (measurableSet_lt he measurable_const) measurable_const
      (Measurable.ite (measurableSet_lt measurable_const he) measurable_const measurable_const)
  have e : (fun x : ℝ => boundedDecayVjp 1 x) = fun x =>
      (if Real.exp (-5 * Real.sigmoid x) < 1 - 1 / 16777216 then (1 : ℝ)
        else if 1 - 1 / 16777216 < Real.exp (-5 * Real.sigmoid x) then 0 else 1 / 2)
      * Real.exp (-5 * Real.sigmoid x) * -5 * (1 - Real.sigmoid x) * Real.sigmoid x := by
    funext x
    rw [boundedDecayVjp_real, sigmoid_real]
  rw [e]
  exact (((hc.mul he).mul measurable_const).mul (measurable_const.sub hσ)).mul hσ

/-- φ'(x)² ≤ 25/16: the cap factor is at most 1, exp(−5σ) ≤ 1, σ (1 − σ) ≤ 1/4. -/
lemma boundedDecayVjp_one_sq_le (x : ℝ) : (boundedDecayVjp 1 x) ^ 2 ≤ 25 / 16 := by
  have h0 := Real.sigmoid_pos x
  have h1 := Real.sigmoid_lt_one x
  rw [boundedDecayVjp_real, sigmoid_real]
  set s := Real.sigmoid x
  set a := Real.exp (-5 * s)
  have ha0 : 0 < a := Real.exp_pos _
  have ha1 : a ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
  have hq0 : 0 ≤ (1 - s) * s := by nlinarith
  have hq : (1 - s) * s ≤ 1 / 4 := by nlinarith [sq_nonneg (s - 1 / 2)]
  have hk0 : 0 ≤ a * ((1 - s) * s) := by positivity
  have hk1 : a * ((1 - s) * s) ≤ 1 / 4 := by nlinarith
  have hk : (a * ((1 - s) * s)) ^ 2 ≤ 1 / 16 := by nlinarith
  split_ifs <;> nlinarith

/-- 1/9 ≤ σ(x) for x ≥ −2 (exp 2 < 8). -/
private lemma sigmoid_ge_ninth {x : ℝ} (hx : -2 ≤ x) : 1 / 9 ≤ Real.sigmoid x := by
  have he1 := Real.exp_one_lt_d9
  have he0 := Real.exp_pos 1
  have e2 : Real.exp 2 = Real.exp 1 * Real.exp 1 := by rw [← Real.exp_add]; norm_num
  have hle : Real.exp (-x) ≤ Real.exp 2 := Real.exp_le_exp.2 (by linarith)
  have hpos := Real.exp_pos (-x)
  have hs : Real.sigmoid x * (1 + Real.exp (-x)) = 1 := by
    rw [Real.sigmoid_def]; exact inv_mul_cancel₀ (by positivity)
  have hσ := Real.sigmoid_pos x
  have hE : Real.exp (-x) < 8 := by nlinarith
  nlinarith [mul_le_mul_of_nonneg_left hE.le hσ.le]

/-- On x ≥ −2, the decay gate is strictly below its float32 cap. -/
private lemma decay_lt_cap {x : ℝ} (hx : -2 ≤ x) :
    Real.exp (-5 * Real.sigmoid x) < 1 - 1 / 16777216 := by
  have hs := sigmoid_ge_ninth hx
  have hb := Real.add_one_le_exp (5 * Real.sigmoid x)
  have hab : Real.exp (-5 * Real.sigmoid x) * Real.exp (5 * Real.sigmoid x) = 1 := by
    rw [← Real.exp_add]
    norm_num
  have h := mul_le_mul_of_nonneg_left (show 14 / 9 ≤ Real.exp (5 * Real.sigmoid x) by linarith)
    (Real.exp_pos (-5 * Real.sigmoid x)).le
  nlinarith

/-- On [−2, 2], the negative derivative of the uncapped gate is at least 5 e⁻⁵ / 11. -/
private lemma decay_slope_ge {x : ℝ} (hlo : -2 ≤ x) (hhi : x ≤ 2) :
    5 * Real.exp (-5) / 11 ≤ 5 * (Real.exp (-5 * Real.sigmoid x) *
      ((1 - Real.sigmoid x) * Real.sigmoid x)) := by
  have hs1 := sigmoid_ge_ninth hlo
  have hs2 := sigmoid_ge_ninth (x := -x) (by linarith)
  rw [Real.sigmoid_neg] at hs2
  have hlt := Real.sigmoid_lt_one x
  have ha : Real.exp (-5) ≤ Real.exp (-5 * Real.sigmoid x) := Real.exp_le_exp.2 (by linarith)
  have hq : 1 / 11 ≤ (1 - Real.sigmoid x) * Real.sigmoid x := by
    nlinarith [mul_nonneg (sub_nonneg.2 hs1) (sub_nonneg.2 hs2)]
  have h := mul_le_mul ha hq (by norm_num) (Real.exp_pos (-5 * Real.sigmoid x)).le
  linarith

/-- Two inputs in [−2, 2] see at least the minimum slope of the uncapped gate. -/
lemma boundedDecay_change_sq_ge {a b : ℝ} (ha : a ∈ Set.Icc (-2 : ℝ) 2)
    (hb : b ∈ Set.Icc (-2 : ℝ) 2) :
    (5 * Real.exp (-5) / 11) ^ 2 * (b - a) ^ 2 ≤ (boundedDecay b - boundedDecay a) ^ 2 := by
  let c : ℝ := 5 * Real.exp (-5) / 11
  have hc : 0 ≤ c := by
    dsimp [c]
    positivity
  let g (x : ℝ) := -Real.exp (-5 * Real.sigmoid x)
  have hg (x : ℝ) : HasDerivAt g
      (5 * (Real.exp (-5 * Real.sigmoid x) * ((1 - Real.sigmoid x) * Real.sigmoid x))) x :=
    (((Real.hasDerivAt_sigmoid x).const_mul (-5)).exp.neg).congr_deriv (by ring)
  have hg_eq {x : ℝ} (hx : x ∈ Set.Icc (-2 : ℝ) 2) : g x = -boundedDecay x := by
    rw [boundedDecay_real, sigmoid_real, min_eq_left (decay_lt_cap hx.1).le]
  have hinc (x y : ℝ) (hx : x ∈ Set.Icc (-2 : ℝ) 2) (hy : y ∈ Set.Icc (-2 : ℝ) 2) (hxy : x ≤ y) :
      c * (y - x) ≤ boundedDecay x - boundedDecay y := by
    have h : c * (y - x) ≤ g y - g x := by
      apply (convex_Icc (-2 : ℝ) 2).mul_sub_le_image_sub_of_le_deriv
        (fun z _ => (hg z).continuousAt.continuousWithinAt) _ _ x hx y hy hxy
      · exact fun z _ => (hg z).differentiableAt.differentiableWithinAt
      · rw [interior_Icc]
        intro z hz
        rw [(hg z).deriv]
        exact decay_slope_ge hz.1.le hz.2.le
    rw [hg_eq hx, hg_eq hy] at h
    linarith
  have hsq (x y : ℝ) (hx : x ∈ Set.Icc (-2 : ℝ) 2) (hy : y ∈ Set.Icc (-2 : ℝ) 2) (hxy : x ≤ y) :
      c ^ 2 * (y - x) ^ 2 ≤ (boundedDecay x - boundedDecay y) ^ 2 := by
    rw [← mul_pow]
    exact pow_le_pow_left₀ (mul_nonneg hc (sub_nonneg.mpr hxy))
      (hinc x y hx hy hxy) 2
  rcases le_total a b with hab | hba
  · simpa only [c, sub_sq_comm (boundedDecay a) (boundedDecay b)] using hsq a b ha hb hab
  · simpa only [c, sub_sq_comm a b] using hsq b a hb ha hba

/-- **Pointwise**: φ'(x)² ≥ 25 e⁻¹⁰ / 121 · (1 − x²/4), using the slope bound on [−2, 2]. -/
lemma boundedDecayVjp_one_sq_ge (x : ℝ) :
    25 * Real.exp (-10) / 121 * (1 - x ^ 2 / 4) ≤ (boundedDecayVjp 1 x) ^ 2 := by
  have hc0 : 0 ≤ 25 * Real.exp (-10) / 121 := by positivity
  by_cases hx : x ^ 2 ≤ 4
  · have hlo : -2 ≤ x := by nlinarith
    have hhi : x ≤ 2 := by nlinarith
    have hs := decay_slope_ge hlo hhi
    rw [boundedDecayVjp_real, sigmoid_real, ite_eq_left (decay_lt_cap hlo)]
    have key := pow_le_pow_left₀ (by positivity : 0 ≤ 5 * Real.exp (-5) / 11) hs 2
    have he : Real.exp (-10) = Real.exp (-5) * Real.exp (-5) := by
      rw [← Real.exp_add]
      norm_num
    calc
      _ ≤ 25 * Real.exp (-10) / 121 := mul_le_of_le_one_right hc0 (by nlinarith [sq_nonneg x])
      _ = (5 * Real.exp (-5) / 11) ^ 2 := by
        rw [he]
        ring
      _ ≤ _ := key.trans_eq (by ring)
  · have : 25 * Real.exp (-10) / 121 * (1 - x ^ 2 / 4) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos hc0 (by linarith)
    exact this.trans (sq_nonneg _)

/-- **Any law in L²**: 25 e⁻¹⁰ / 121 · (1 − E X²/4) ≤ E φ'(X)². -/
theorem boundedDecayVjp_sq_lower_moments {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω}
    [IsProbabilityMeasure μ] (X : Ω → ℝ) (hX : MemLp X 2 μ) :
    25 * Real.exp (-10) / 121 * (1 - (∫ ω, X ω ^ 2 ∂μ) / 4) ≤ ∫ ω, (boundedDecayVjp 1 (X ω)) ^ 2 ∂μ := by
  have hX2 : Integrable (fun ω => X ω ^ 2) μ := hX.integrable_sq
  have hm : AEStronglyMeasurable (fun ω => (boundedDecayVjp 1 (X ω)) ^ 2) μ :=
    ((measurable_boundedDecayVjp_one.comp_aemeasurable hX.aestronglyMeasurable.aemeasurable).pow_const
      2).aestronglyMeasurable
  have hV : Integrable (fun ω => (boundedDecayVjp 1 (X ω)) ^ 2) μ :=
    Integrable.of_bound hm (25 / 16) (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      exact boundedDecayVjp_one_sq_le _)
  have hL : Integrable (fun ω => 25 * Real.exp (-10) / 121 * (1 - X ω ^ 2 / 4)) μ :=
    ((integrable_const 1).sub (hX2.div_const 4)).const_mul _
  calc 25 * Real.exp (-10) / 121 * (1 - (∫ ω, X ω ^ 2 ∂μ) / 4)
      = ∫ ω, 25 * Real.exp (-10) / 121 * (1 - X ω ^ 2 / 4) ∂μ := by
        rw [integral_const_mul, integral_sub (integrable_const 1) (hX2.div_const 4), integral_div]
        simp
    _ ≤ _ := integral_mono hL hV fun ω => boundedDecayVjp_one_sq_ge _

/-- E[vjp(G, X)²] = E[G²] E[φ'(X)²] for G independent of X. -/
theorem boundedDecayVjp_sq_indep {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (G X : Ω → ℝ) (hG : Measurable G) (hX : Measurable X) (hGX : IndepFun G X) :
    ∫ ω, (boundedDecayVjp (G ω) (X ω)) ^ 2 = (∫ ω, G ω ^ 2) * ∫ ω, (boundedDecayVjp 1 (X ω)) ^ 2 := by
  simp_rw [boundedDecayVjp_eq_mul (G _)]
  exact mul_sq_indep G X hG hX hGX _ measurable_boundedDecayVjp_one

end TensorEngine.ActLower
