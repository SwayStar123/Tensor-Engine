/- Backward moments and finite-tensor change bounds for the real-valued bounded-decay gate. The forward secant
   uses a compact interval below the cap. Rounding can erase a change even inside such an interval. -/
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

/-- Below the float32 cap where σ ≥ 1/9: exp(−5σ) ≤ 1 / (1 + 5σ) ≤ 9/14. -/
private lemma exp_lt_cap {s : ℝ} (hs : 1 / 9 ≤ s) : Real.exp (-5 * s) < 1 - 1 / 16777216 := by
  have hb := Real.add_one_le_exp (5 * s)
  have hab : Real.exp (-5 * s) * Real.exp (5 * s) = 1 := by rw [← Real.exp_add]; norm_num
  have ha0 := Real.exp_pos (-5 * s)
  nlinarith [mul_le_mul_of_nonneg_left (show 14 / 9 ≤ Real.exp (5 * s) by linarith) ha0.le]

/-- On x ≥ −2 the gate is below its cap: `boundedDecay x = exp(−5 σ(x))`. -/
lemma boundedDecay_eq_exp {x : ℝ} (hlo : -2 ≤ x) :
    boundedDecay x = Real.exp (-5 * Real.sigmoid x) := by
  rw [boundedDecay_real, sigmoid_real]
  exact min_eq_left (exp_lt_cap (sigmoid_ge_ninth hlo)).le

/-- The gate's slope floor on [−2, 2]: σ, 1 − σ ≥ 1/9, so exp(−5σ) ≥ e⁻⁵ and σ (1 − σ) ≥ 8/81 ≥ 1/11. -/
private lemma slope_ge {x : ℝ} (hlo : -2 ≤ x) (hhi : x ≤ 2) :
    Real.exp (-5) / 11 ≤ Real.exp (-5 * Real.sigmoid x) * ((1 - Real.sigmoid x) * Real.sigmoid x) := by
  have hs1 := sigmoid_ge_ninth hlo
  have hs2 := sigmoid_ge_ninth (x := -x) (by linarith)
  rw [Real.sigmoid_neg] at hs2
  have ha : Real.exp (-5) ≤ Real.exp (-5 * Real.sigmoid x) :=
    Real.exp_le_exp.2 (by linarith [Real.sigmoid_lt_one x])
  have hq : 1 / 11 ≤ (1 - Real.sigmoid x) * Real.sigmoid x := by
    nlinarith [mul_nonneg (sub_nonneg.2 hs1) (sub_nonneg.2 hs2)]
  calc Real.exp (-5) / 11 = Real.exp (-5) * (1 / 11) := by ring
    _ ≤ _ := mul_le_mul ha hq (by norm_num) (Real.exp_pos _).le

/-- **Pointwise**: φ'(x)² ≥ 25 e⁻¹⁰ / 121 · (1 − x²/4). On |x| ≤ 2 the gate is below its cap (the min passes dy) and
    its slope is at least e⁻⁵ · 5/11 (`slope_ge`); elsewhere the left side is negative. -/
lemma boundedDecayVjp_one_sq_ge (x : ℝ) :
    25 * Real.exp (-10) / 121 * (1 - x ^ 2 / 4) ≤ (boundedDecayVjp 1 x) ^ 2 := by
  have hc0 : 0 ≤ 25 * Real.exp (-10) / 121 := by positivity
  by_cases hx : x ^ 2 ≤ 4
  · have hlo : -2 ≤ x := by nlinarith
    have hhi : x ≤ 2 := by nlinarith
    have hk := slope_ge hlo hhi
    rw [boundedDecayVjp_real, sigmoid_real, if_pos (exp_lt_cap (sigmoid_ge_ninth hlo))]
    have e10 : Real.exp (-10) = Real.exp (-5) * Real.exp (-5) := by rw [← Real.exp_add]; norm_num
    have h5 := Real.exp_pos (-5)
    have key : 25 * Real.exp (-10) / 121
        ≤ (1 * Real.exp (-5 * Real.sigmoid x) * -5 * (1 - Real.sigmoid x) * Real.sigmoid x) ^ 2 := by
      have e : (1 * Real.exp (-5 * Real.sigmoid x) * -5 * (1 - Real.sigmoid x) * Real.sigmoid x) ^ 2
          = 25 * (Real.exp (-5 * Real.sigmoid x) * ((1 - Real.sigmoid x) * Real.sigmoid x)) ^ 2 := by ring
      rw [e, e10]
      nlinarith [mul_le_mul hk hk (by positivity) (le_trans (by positivity) hk)]
    have : 25 * Real.exp (-10) / 121 * (1 - x ^ 2 / 4) ≤ 25 * Real.exp (-10) / 121 :=
      mul_le_of_le_one_right hc0 (by nlinarith [sq_nonneg x])
    linarith
  · have : 25 * Real.exp (-10) / 121 * (1 - x ^ 2 / 4) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos hc0 (by linarith)
    linarith [sq_nonneg (boundedDecayVjp 1 x)]

private lemma change_ge_of_slope {lo hi c a b : ℝ}
    (heq : ∀ x ∈ Set.Icc lo hi, boundedDecay x = Real.exp (-5 * Real.sigmoid x))
    (hs : ∀ x ∈ Set.Icc lo hi, c ≤ 5 * (Real.exp (-5 * Real.sigmoid x) *
      ((1 - Real.sigmoid x) * Real.sigmoid x)))
    (ha : a ∈ Set.Icc lo hi) (hb : b ∈ Set.Icc lo hi) :
    c * |a - b| ≤ |boundedDecay a - boundedDecay b| := by
  have hf : ∀ x : ℝ, HasDerivAt (fun y => -Real.exp (-5 * Real.sigmoid y))
      (5 * (Real.exp (-5 * Real.sigmoid x) * ((1 - Real.sigmoid x) * Real.sigmoid x))) x := fun x => by
    convert (((Real.hasDerivAt_sigmoid x).const_mul (-5)).exp).neg using 1
    ring
  have grow := (convex_Icc lo hi).mul_sub_le_image_sub_of_le_deriv
    (fun x _ => (hf x).continuousAt.continuousWithinAt)
    (fun x _ => (hf x).differentiableAt.differentiableWithinAt) (C := c) (fun x hx => by
      rw [(hf x).deriv]
      exact hs x (interior_subset hx))
  rw [heq a ha, heq b hb]
  rcases le_total a b with h | h
  · have hg := grow a ha b hb h
    rw [abs_of_nonpos (sub_nonpos.mpr h)]
    calc
      _ ≤ Real.exp (-5 * Real.sigmoid a) - Real.exp (-5 * Real.sigmoid b) := by linarith
      _ ≤ _ := le_abs_self _
  · have hg := grow b hb a ha h
    rw [abs_of_nonneg (sub_nonneg.mpr h), abs_sub_comm (Real.exp (-5 * Real.sigmoid a)) _]
    calc
      _ ≤ Real.exp (-5 * Real.sigmoid b) - Real.exp (-5 * Real.sigmoid a) := by linarith
      _ ≤ _ := le_abs_self _

/-- The real gate moves by at least (5 e⁻⁵ / 11) |a − b| between endpoints in [−2, 2]. -/
lemma boundedDecay_change_ge {a b : ℝ} (ha : a ∈ Set.Icc (-2 : ℝ) 2) (hb : b ∈ Set.Icc (-2 : ℝ) 2) :
    5 * Real.exp (-5) / 11 * |a - b| ≤ |boundedDecay a - boundedDecay b| :=
  change_ge_of_slope (fun _ hx => boundedDecay_eq_exp hx.1)
    (fun _ hx => by linarith [slope_ge hx.1 hx.2]) ha hb

private lemma change_energy_of_secant {lo hi c : ℝ} {n : ℕ}
    (hc : 0 ≤ c) (hs : ∀ a b : ℝ, a ∈ Set.Icc lo hi → b ∈ Set.Icc lo hi →
      c * |a - b| ≤ |boundedDecay a - boundedDecay b|)
    (x d : Fin n → ℝ) (S : Finset (Fin n))
    (hS : ∀ i ∈ S, x i ∈ Set.Icc lo hi ∧ x i + d i ∈ Set.Icc lo hi) :
    c ^ 2 * ∑ i ∈ S, d i ^ 2 ≤ ∑ i, (boundedDecay (x i + d i) - boundedDecay (x i)) ^ 2 := by
  rw [Finset.mul_sum]
  calc
    _ ≤ ∑ i ∈ S, (boundedDecay (x i + d i) - boundedDecay (x i)) ^ 2 :=
      Finset.sum_le_sum fun i hi => by
        obtain ⟨h1, h2⟩ := hS i hi
        have h := hs _ _ h2 h1
        rw [add_sub_cancel_left] at h
        rw [← sq_abs (d i), ← sq_abs (boundedDecay (x i + d i) - boundedDecay (x i)), ← mul_pow]
        exact pow_le_pow_left₀ (mul_nonneg hc (abs_nonneg _)) h 2
    _ ≤ ∑ i, (boundedDecay (x i + d i) - boundedDecay (x i)) ^ 2 :=
        Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ S) fun _ _ _ => sq_nonneg _

/-- A fixed compact interval below the cap gives a positive finite-tensor bound on any selected input-change energy.
    Distinct endpoints inside a nontrivial interval give a nonzero witness. Init or training can leave the interval. -/
theorem boundedDecay_change_energy_on (lo hi : ℝ) (hcap : Real.exp (-5 * Real.sigmoid lo) ≤ 1 - 1 / 16777216) :
    ∃ c : ℝ, 0 < c ∧ ∀ (n : ℕ) (x d : Fin n → ℝ) (S : Finset (Fin n)),
      (∀ i ∈ S, x i ∈ Set.Icc lo hi ∧ x i + d i ∈ Set.Icc lo hi) →
      c ^ 2 * ∑ i ∈ S, d i ^ 2 ≤ ∑ i, (boundedDecay (x i + d i) - boundedDecay (x i)) ^ 2 := by
  let c := 5 * (Real.exp (-5) * ((1 - Real.sigmoid hi) * Real.sigmoid lo))
  have hc : 0 < c := by
    dsimp [c]
    exact mul_pos (by norm_num) (mul_pos (Real.exp_pos _) (mul_pos
      (sub_pos.mpr (Real.sigmoid_lt_one _)) (Real.sigmoid_pos _)))
  refine ⟨c, hc, fun n x d S hS => change_energy_of_secant hc.le (fun a b ha hb => ?_) x d S hS⟩
  refine change_ge_of_slope (fun y hy => ?_) (fun y hy => ?_) ha hb
  · rw [boundedDecay_real, sigmoid_real]
    apply min_eq_left
    exact (Real.exp_le_exp.2 (by linarith [Real.sigmoid_monotone hy.1])).trans hcap
  · have h₁ := Real.sigmoid_monotone hy.1
    have h₂ := Real.sigmoid_monotone hy.2
    have hE : Real.exp (-5) ≤ Real.exp (-5 * Real.sigmoid y) :=
      Real.exp_le_exp.2 (by linarith [Real.sigmoid_lt_one y])
    have hprod := mul_le_mul (sub_le_sub_left h₂ 1) h₁ (Real.sigmoid_pos _).le
      (sub_nonneg.mpr (Real.sigmoid_lt_one y).le)
    have hprod0 := mul_nonneg (sub_nonneg.mpr (Real.sigmoid_lt_one hi).le) (Real.sigmoid_pos lo).le
    exact mul_le_mul_of_nonneg_left (mul_le_mul hE hprod hprod0 (Real.exp_pos _).le) (by norm_num)

/-- The real gate's total change energy bounds (5 e⁻⁵ / 11)² times the energy on the in-range entries. -/
theorem boundedDecay_change_energy {n : ℕ} (x d : Fin n → ℝ) (S : Finset (Fin n))
    (hS : ∀ i ∈ S, -2 ≤ x i ∧ x i ≤ 2 ∧ -2 ≤ x i + d i ∧ x i + d i ≤ 2) :
    25 * Real.exp (-10) / 121 * ∑ i ∈ S, d i ^ 2
      ≤ ∑ i, (boundedDecay (x i + d i) - boundedDecay (x i)) ^ 2 := by
  have e10 : 25 * Real.exp (-10) / 121 = (5 * Real.exp (-5) / 11) ^ 2 := by
    rw [show (-10 : ℝ) = -5 + -5 by norm_num, Real.exp_add]
    ring
  rw [e10]
  refine change_energy_of_secant (by positivity) (fun _ _ => boundedDecay_change_ge) x d S fun i hi => ?_
  obtain ⟨h1, h2, h3, h4⟩ := hS i hi
  exact ⟨⟨h1, h2⟩, ⟨h3, h4⟩⟩

/-- A change with a positive in-range energy share retains that share up to a width-independent constant. -/
theorem boundedDecay_change_ms {n : ℕ} (x d : Fin n → ℝ) (S : Finset (Fin n)) (θ : ℝ)
    (hS : ∀ i ∈ S, -2 ≤ x i ∧ x i ≤ 2 ∧ -2 ≤ x i + d i ∧ x i + d i ≤ 2)
    (hθ : θ * ∑ i, d i ^ 2 ≤ ∑ i ∈ S, d i ^ 2) :
    25 * Real.exp (-10) / 121 * θ * meanSquare n d
      ≤ meanSquare n (fun i => boundedDecay (x i + d i) - boundedDecay (x i)) := by
  rw [meanSquare_eq, meanSquare_eq, ← mul_div_assoc, mul_assoc]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
  exact (mul_le_mul_of_nonneg_left hθ (by positivity)).trans (boundedDecay_change_energy x d S hS)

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
