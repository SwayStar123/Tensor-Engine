/- Lower tail of a sum of independent NONNEGATIVE random variables from two moments (Chernoff with the bound
   e^{-u} ≤ 1 - u + u²/2, u ≥ 0): if Y_i ≥ 0 are independent with E Y_i = v_i and E Y_i² ≤ κ v_i², then for t ≥ 0
       P(Σ Y_i ≤ Σ v_i - t) ≤ exp(-t² / (2 κ Σ v_i²)).
   For Y_i = X_i² with X_i ~ N(0, v_i): E Y² = 3 v², so κ = 3: the confinement statistic's lower tail. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Probability.Independence.Integration
import Mathlib.Probability.Moments.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

open MeasureTheory ProbabilityTheory Real

namespace TensorEngine.Sched3

lemma exp_neg_le_quad (u : ℝ) (hu : 0 ≤ u) : exp (-u) ≤ 1 - u + u ^ 2 / 2 := by
  have h := Real.quadratic_le_exp_of_nonneg hu
  have hpos : 0 < 1 + u + u ^ 2 / 2 := by positivity
  rw [Real.exp_neg, inv_eq_one_div, div_le_iff₀ (exp_pos u)]
  have : 1 ≤ (1 - u + u ^ 2 / 2) * (1 + u + u ^ 2 / 2) := by nlinarith [sq_nonneg (u ^ 2)]
  have h2 : 0 ≤ 1 - u + u ^ 2 / 2 := by nlinarith [sq_nonneg (u - 1)]
  nlinarith [mul_le_mul_of_nonneg_left h h2]

theorem lower_tail_nonneg {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {n : ℕ} (Y : Fin n → Ω → ℝ) (v : Fin n → ℝ) (κ t : ℝ)
    (hmeas : ∀ i, AEMeasurable (Y i)) (hind : iIndepFun Y) (hnn : ∀ i ω, 0 ≤ Y i ω)
    (hint2 : ∀ i, Integrable (fun ω => Y i ω ^ 2)) (hmean : ∀ i, ∫ ω, Y i ω = v i)
    (h2 : ∀ i, ∫ ω, Y i ω ^ 2 ≤ κ * v i ^ 2) (hκ : 0 < κ) (hpos : 0 < ∑ i, v i ^ 2) (ht : 0 ≤ t) :
    (volume : Measure Ω).real {ω | ∑ i, Y i ω ≤ ∑ i, v i - t} ≤ exp (-(t ^ 2) / (2 * κ * ∑ i, v i ^ 2)) := by
  set V2 := ∑ i, v i ^ 2 with hV2
  set lam := t / (κ * V2) with hlam
  have hlam0 : 0 ≤ lam := div_nonneg ht (by positivity)
  have hint1 : ∀ i, Integrable (Y i) := fun i =>
    ((memLp_two_iff_integrable_sq (hmeas i).aestronglyMeasurable).mpr (hint2 i)).integrable one_le_two
  -- each factor: E exp(-λ Y) ≤ 1 - λ v + λ² κ v² / 2 ≤ exp(-λ v + λ² κ v² / 2)
  have hexpint : ∀ i, Integrable (fun ω => exp (-lam * Y i ω)) := fun i => by
    refine Integrable.of_bound (C := 1) ?_ (Filter.Eventually.of_forall fun ω => ?_)
    · exact ((hmeas i).const_mul (-lam)).exp.aestronglyMeasurable
    · rw [Real.norm_eq_abs, abs_of_pos (exp_pos _)]
      exact Real.exp_le_one_iff.mpr (by nlinarith [hnn i ω])
  have hfactor : ∀ i, mgf (Y i) volume (-lam) ≤ exp (-lam * v i + lam ^ 2 * κ * v i ^ 2 / 2) := by
    intro i
    have hpt : ∀ ω, exp (-lam * Y i ω) ≤ 1 - lam * Y i ω + lam ^ 2 * Y i ω ^ 2 / 2 := fun ω => by
      have := exp_neg_le_quad (lam * Y i ω) (mul_nonneg hlam0 (hnn i ω))
      rw [neg_mul]
      nlinarith [this]
    have hrhs : Integrable (fun ω => 1 - lam * Y i ω + lam ^ 2 * Y i ω ^ 2 / 2) :=
      ((integrable_const 1).sub ((hint1 i).const_mul lam)).add (((hint2 i).const_mul (lam ^ 2)).div_const 2)
    calc mgf (Y i) volume (-lam) = ∫ ω, exp (-lam * Y i ω) := rfl
      _ ≤ ∫ ω, (1 - lam * Y i ω + lam ^ 2 * Y i ω ^ 2 / 2) := integral_mono (hexpint i) hrhs hpt
      _ = 1 - lam * v i + lam ^ 2 * (∫ ω, Y i ω ^ 2) / 2 := by
          have hA : Integrable (fun ω => 1 - lam * Y i ω) := (integrable_const 1).sub ((hint1 i).const_mul lam)
          have hB : Integrable (fun ω => lam ^ 2 * Y i ω ^ 2 / 2) := ((hint2 i).const_mul (lam ^ 2)).div_const 2
          have hC : Integrable (fun ω => lam * Y i ω) := (hint1 i).const_mul lam
          rw [integral_add hA hB, integral_sub (integrable_const 1) hC, integral_const_mul, hmean i,
            integral_div, integral_const_mul]
          simp
      _ ≤ 1 + (-lam * v i + lam ^ 2 * κ * v i ^ 2 / 2) := by
          have := mul_le_mul_of_nonneg_left (h2 i) (sq_nonneg lam)
          nlinarith
      _ ≤ exp (-lam * v i + lam ^ 2 * κ * v i ^ 2 / 2) := by
          have := Real.add_one_le_exp (-lam * v i + lam ^ 2 * κ * v i ^ 2 / 2)
          linarith
  have hsum_fun : (fun ω => ∑ i, Y i ω) = ∑ i, Y i := by
    funext ω; simp [Finset.sum_apply]
  have hint_sum : Integrable (fun ω => exp (-lam * (∑ i, Y i) ω)) := by
    refine Integrable.of_bound (C := 1) ?_ (Filter.Eventually.of_forall fun ω => ?_)
    · have : AEMeasurable (∑ i, Y i) := Finset.aemeasurable_sum _ fun i _ => hmeas i
      exact (this.const_mul (-lam)).exp.aestronglyMeasurable
    · rw [Real.norm_eq_abs, abs_of_pos (exp_pos _)]
      refine Real.exp_le_one_iff.mpr ?_
      have : 0 ≤ (∑ i, Y i) ω := by
        rw [Finset.sum_apply]; exact Finset.sum_nonneg fun i _ => hnn i ω
      nlinarith
  have hch := measure_le_le_exp_mul_mgf (μ := volume) (X := ∑ i, Y i) (∑ i, v i - t)
    (neg_nonpos.mpr hlam0) hint_sum
  rw [hind.mgf_sum₀ hmeas] at hch
  have hprod : ∏ i ∈ Finset.univ, mgf (Y i) volume (-lam)
      ≤ ∏ i ∈ Finset.univ, exp (-lam * v i + lam ^ 2 * κ * v i ^ 2 / 2) :=
    Finset.prod_le_prod₀ (fun i _ => mgf_nonneg) fun i _ => hfactor i
  rw [← Real.exp_sum] at hprod
  have hset : {ω | ∑ i, Y i ω ≤ ∑ i, v i - t} = {ω | (∑ i, Y i) ω ≤ ∑ i, v i - t} := by
    ext ω; simp [Finset.sum_apply]
  rw [hset]
  refine hch.trans ?_
  calc exp (- -lam * (∑ i, v i - t)) * ∏ i ∈ Finset.univ, mgf (Y i) volume (-lam)
      ≤ exp (- -lam * (∑ i, v i - t)) * exp (∑ i, (-lam * v i + lam ^ 2 * κ * v i ^ 2 / 2)) :=
        mul_le_mul_of_nonneg_left hprod (exp_pos _).le
    _ = exp (-lam * t + lam ^ 2 * κ * V2 / 2) := by
        rw [← Real.exp_add]
        congr 1
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_div, ← Finset.mul_sum, hV2]
        ring
    _ = exp (-(t ^ 2) / (2 * κ * V2)) := by
        congr 1
        rw [hlam]
        field_simp
        ring

end TensorEngine.Sched3
