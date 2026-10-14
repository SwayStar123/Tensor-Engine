/- Chi-square lower tail (area TrainedAttention, the Gaussian witness): for n independent standard Gaussians
   P(Σ Z_i² ≤ n/2) ≤ (e^(1/4)/√2)^n ≈ 0.908^n (Chernoff with E exp(-Z²/2) = 1/√2). This is the probability bound of the
   embedding's norm-input lower-bound event (the embedding output at a position is a Gaussian column). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.NormNum

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.TrainedAttn.Chi

/-- E exp(-x^2/2) under N(0,1) = 1/sqrt 2. -/
theorem integral_exp_neg_half_sq : ∫ x : ℝ, Real.exp (-(1/2 : ℝ) * x ^ 2) ∂(gaussianReal 0 1) = 1 / Real.sqrt 2 := by
  rw [integral_gaussianReal_eq_integral_smul (by norm_num : (1 : NNReal) ≠ 0)]
  simp only [gaussianPDFReal_def, smul_eq_mul]
  have : ∀ x : ℝ, (Real.sqrt (2 * Real.pi * ((1 : NNReal) : ℝ)))⁻¹ * Real.exp (-(x - 0) ^ 2 / (2 * ((1 : NNReal) : ℝ))) * Real.exp (-(1/2 : ℝ) * x ^ 2) = (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-1 * x ^ 2) := by
    intro x
    simp only [NNReal.coe_one, mul_one, sub_zero]
    rw [mul_assoc, ← Real.exp_add]
    congr 2
    ring
  simp_rw [this]
  rw [integral_const_mul, integral_gaussian]
  simp
  have hpi : Real.sqrt Real.pi ≠ 0 := by positivity
  field_simp

theorem integrable_exp_neg_half_sq : Integrable (fun x : ℝ => Real.exp (-(1/2 : ℝ) * x ^ 2)) (gaussianReal 0 1) := by
  refine Integrable.of_bound (C := 1) (by fun_prop : AEStronglyMeasurable _ _) (ae_of_all _ fun x => ?_)
  rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
  rw [Real.exp_le_one_iff]
  nlinarith [sq_nonneg x]

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The mgf of Z² at -1/2 for a standard Gaussian. -/
theorem mgf_sq_half {μ : Measure Ω} [IsProbabilityMeasure μ] {Z : Ω → ℝ} (hZ : HasLaw Z (gaussianReal 0 1) μ) :
    mgf (fun ω => Z ω ^ 2) μ (-(1/2)) = 1 / Real.sqrt 2 := by
  unfold mgf
  have h := hZ.integral_comp (f := fun x : ℝ => Real.exp (-(1/2 : ℝ) * x ^ 2)) (by fun_prop)
  have e : (fun ω => Real.exp (-(1/2 : ℝ) * Z ω ^ 2)) = fun ω => (fun x : ℝ => Real.exp (-(1/2 : ℝ) * x ^ 2)) (Z ω) := rfl
  rw [e]
  exact h.trans integral_exp_neg_half_sq

theorem integrable_exp_sq_half {μ : Measure Ω} [IsProbabilityMeasure μ] {Z : Ω → ℝ} (hZ : HasLaw Z (gaussianReal 0 1) μ) :
    Integrable (fun ω => Real.exp (-(1/2 : ℝ) * Z ω ^ 2)) μ := by
  have h := integrable_exp_neg_half_sq
  rw [← hZ.map_eq] at h
  exact (integrable_map_measure (by fun_prop) hZ.aemeasurable).1 h

/-- **Chi-square lower tail**: for n independent standard Gaussians, P(Σ Z_i² ≤ n/2) ≤ (e^(1/4)/√2)^n. -/
theorem chi_lower {μ : Measure Ω} [IsProbabilityMeasure μ] {n : ℕ} {Z : Fin n → Ω → ℝ}
    (hind : iIndepFun Z μ) (hmeas : ∀ i, Measurable (Z i)) (hlaw : ∀ i, HasLaw (Z i) (gaussianReal 0 1) μ) :
    μ.real {ω | ∑ i, Z i ω ^ 2 ≤ (n : ℝ) / 2} ≤ (Real.exp (1/4) / Real.sqrt 2) ^ n := by
  have hind2 : iIndepFun (fun i ω => Z i ω ^ 2) μ := hind.comp (fun _ x => x ^ 2) (fun _ => by fun_prop)
  have hint : Integrable (fun ω => Real.exp ((-(1/2 : ℝ)) * ∑ i, Z i ω ^ 2)) μ := by
    refine Integrable.of_bound (C := 1) (by
      have : Measurable (fun ω => ∑ i, Z i ω ^ 2) := Finset.measurable_sum _ fun i _ => (hmeas i).pow_const 2
      fun_prop) (ae_of_all _ fun ω => ?_)
    rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), Real.exp_le_one_iff]
    have : 0 ≤ ∑ i, Z i ω ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
    linarith
  have h := measure_le_le_exp_mul_mgf (μ := μ) (X := fun ω => ∑ i, Z i ω ^ 2) (t := -(1/2)) ((n : ℝ) / 2) (by norm_num) hint
  have hmgf : mgf (fun ω => ∑ i, Z i ω ^ 2) μ (-(1/2)) = (1 / Real.sqrt 2) ^ n := by
    have := hind2.mgf_sum (t := -(1/2)) (fun i => (hmeas i).pow_const 2) Finset.univ
    have e : (∑ i : Fin n, (fun ω => Z i ω ^ 2)) = fun ω => ∑ i, Z i ω ^ 2 := by
      funext ω; simp [Finset.sum_apply]
    rw [e] at this
    rw [this, Finset.prod_congr rfl (fun i _ => mgf_sq_half (hlaw i))]
    simp
  rw [hmgf] at h
  refine h.trans (le_of_eq ?_)
  have e1 : Real.exp (- -(1/2 : ℝ) * ((n : ℝ) / 2)) = Real.exp (1/4) ^ n := by
    rw [← Real.exp_nat_mul]; congr 1; ring
  rw [e1, ← mul_pow, mul_one_div]

end TensorEngine.Rules.TrainedAttn.Chi
