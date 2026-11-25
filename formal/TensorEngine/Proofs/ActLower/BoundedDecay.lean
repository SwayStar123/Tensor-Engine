/- bounded_decay's executed backward (`Ops.boundedDecayVjp`) bounded below over an O(1) input: it factors through dy,
   and φ'(x)² ≥ c (1 − x²/4) pointwise (on |x| ≤ 2 the gate is below its cap), hence in mean square over any law in
   L². -/
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import Mathlib.MeasureTheory.Function.L2Space
import TensorEngine.OpsReal.Elementwise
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

/-- **Pointwise**: φ'(x)² ≥ 25 e⁻¹⁰ / 121 · (1 − x²/4). On |x| ≤ 2: σ, 1 − σ ≥ 1/9, so exp(−5σ) ≤ 9/14 is below the
    cap (the min passes dy), exp(−5σ) ≥ e⁻⁵ and σ (1 − σ) ≥ 8/81 ≥ 1/11; elsewhere the left side is negative. -/
lemma boundedDecayVjp_one_sq_ge (x : ℝ) :
    25 * Real.exp (-10) / 121 * (1 - x ^ 2 / 4) ≤ (boundedDecayVjp 1 x) ^ 2 := by
  have hc0 : 0 ≤ 25 * Real.exp (-10) / 121 := by positivity
  by_cases hx : x ^ 2 ≤ 4
  · have hlo : -2 ≤ x := by nlinarith
    have hhi : x ≤ 2 := by nlinarith
    have hs1 := sigmoid_ge_ninth hlo
    have hs2 := sigmoid_ge_ninth (x := -x) (by linarith)
    rw [Real.sigmoid_neg] at hs2
    have hlt := Real.sigmoid_lt_one x
    rw [boundedDecayVjp_real, sigmoid_real]
    set s := Real.sigmoid x
    -- below the cap: exp(−5s) ≤ 1 / (1 + 5s) ≤ 9/14
    have hb := Real.add_one_le_exp (5 * s)
    have hab : Real.exp (-5 * s) * Real.exp (5 * s) = 1 := by rw [← Real.exp_add]; norm_num
    have ha0 := Real.exp_pos (-5 * s)
    have hcap : Real.exp (-5 * s) < 1 - 1 / 16777216 := by
      nlinarith [mul_le_mul_of_nonneg_left (show 14 / 9 ≤ Real.exp (5 * s) by linarith) ha0.le]
    rw [if_pos hcap]
    have ha : Real.exp (-5) ≤ Real.exp (-5 * s) := Real.exp_le_exp.2 (by linarith)
    have e10 : Real.exp (-10) = Real.exp (-5) * Real.exp (-5) := by rw [← Real.exp_add]; norm_num
    have h5 := Real.exp_pos (-5)
    have hq : 1 / 11 ≤ (1 - s) * s := by nlinarith [mul_nonneg (sub_nonneg.2 hs1) (sub_nonneg.2 hs2)]
    have ha2 : Real.exp (-10) ≤ Real.exp (-5 * s) ^ 2 := by
      rw [e10]; nlinarith [mul_le_mul ha ha h5.le ha0.le]
    have hq2 : 1 / 121 ≤ ((1 - s) * s) ^ 2 := by nlinarith [mul_le_mul hq hq (by norm_num) (by linarith)]
    have key : 25 * Real.exp (-10) / 121 ≤ (1 * Real.exp (-5 * s) * -5 * (1 - s) * s) ^ 2 := by
      have : (1 * Real.exp (-5 * s) * -5 * (1 - s) * s) ^ 2 = 25 * (Real.exp (-5 * s) ^ 2 * ((1 - s) * s) ^ 2) := by
        ring
      rw [this]
      have := mul_le_mul ha2 hq2 (by norm_num) (sq_nonneg _)
      linarith
    have : 25 * Real.exp (-10) / 121 * (1 - x ^ 2 / 4) ≤ 25 * Real.exp (-10) / 121 :=
      mul_le_of_le_one_right hc0 (by nlinarith [sq_nonneg x])
    linarith
  · have : 25 * Real.exp (-10) / 121 * (1 - x ^ 2 / 4) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos hc0 (by linarith)
    linarith [sq_nonneg (boundedDecayVjp 1 x)]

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
