/- Laurent–Massart lower tail for Σ X_i², X_i ~ N(0, v_i) independent:
       P(Σ X_i² ≤ Σ v_i - t) ≤ exp(-t² / (4 Σ v_i²))   (t ≥ 0),
   from the exact Gaussian Laplace transform E exp(-λ X²) = 1/√(1 + 2λv) and log(1 + u) ≥ u - u²/2. -/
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
import Mathlib.Tactic.Push

open MeasureTheory ProbabilityTheory Real

namespace TensorEngine.Sched3

/-- E exp(-λ X²) = 1/√(1 + 2 λ v) for X ~ N(0, v), λ ≥ 0. -/
lemma gauss_laplace_sq (v : NNReal) (lam : ℝ) (hlam : 0 ≤ lam) :
    ∫ x, exp (-lam * x ^ 2) ∂(gaussianReal 0 v) = 1 / Real.sqrt (1 + 2 * lam * v) := by
  by_cases hv : v = 0
  · subst hv; simp [gaussianReal_zero_var]
  have hv' : (0 : ℝ) < v := lt_of_le_of_ne v.coe_nonneg (by exact_mod_cast (Ne.symm hv))
  rw [integral_gaussianReal_eq_integral_smul hv]
  set b := lam + 1 / (2 * (v : ℝ)) with hb
  have hbpos : 0 < b := by positivity
  have hpt : ∀ x : ℝ, gaussianPDFReal 0 v x • exp (-lam * x ^ 2)
      = (Real.sqrt (2 * π * v))⁻¹ * exp (-b * x ^ 2) := by
    intro x
    rw [gaussianPDFReal, smul_eq_mul, mul_assoc, ← Real.exp_add]
    congr 2
    rw [hb]; field_simp; ring
  simp_rw [hpt]
  rw [integral_const_mul, integral_gaussian]
  have h2 : (0 : ℝ) < 2 * π * v := by positivity
  rw [← div_eq_inv_mul, ← Real.sqrt_div' _ h2.le]
  rw [one_div, ← Real.sqrt_inv]
  congr 1
  rw [hb]; field_simp; ring

/-- log(1 + u) ≥ u - u²/2, hence exp(u - u²/2) ≤ 1 + u, for u ≥ 0. -/
lemma exp_sub_half_sq_le (u : ℝ) (hu : 0 ≤ u) : exp (u - u ^ 2 / 2) ≤ 1 + u := by
  have h := Real.le_log_one_add_of_nonneg hu
  have h2 : u - u ^ 2 / 2 ≤ 2 * u / (u + 2) := by
    rw [le_div_iff₀ (by linarith)]; nlinarith [pow_nonneg hu 3]
  calc exp (u - u ^ 2 / 2) ≤ exp (log (1 + u)) := Real.exp_le_exp.mpr (h2.trans h)
    _ = 1 + u := Real.exp_log (by linarith)

/-- 1/√(1 + u) ≤ exp(-u/2 + u²/4) for u ≥ 0. -/
lemma inv_sqrt_le_exp (u : ℝ) (hu : 0 ≤ u) : 1 / Real.sqrt (1 + u) ≤ exp (-u / 2 + u ^ 2 / 4) := by
  have hpos : 0 < 1 + u := by linarith
  have hs : 0 < Real.sqrt (1 + u) := Real.sqrt_pos.mpr hpos
  rw [div_le_iff₀ hs]
  have key : 1 ≤ exp (-u / 2 + u ^ 2 / 4) ^ 2 * (1 + u) := by
    rw [← Real.exp_nat_mul]
    have h := exp_sub_half_sq_le u hu
    have e : ((2 : ℕ) : ℝ) * (-u / 2 + u ^ 2 / 4) = -(u - u ^ 2 / 2) := by push_cast; ring
    rw [e, Real.exp_neg]
    rw [inv_mul_eq_div, le_div_iff₀ (exp_pos _), one_mul]
    exact h
  have hE : 0 ≤ exp (-u / 2 + u ^ 2 / 4) := (exp_pos _).le
  -- 1 ≤ E² (1+u) ⇒ 1 ≤ E √(1+u)
  have hsq : (exp (-u / 2 + u ^ 2 / 4) * Real.sqrt (1 + u)) ^ 2 = exp (-u / 2 + u ^ 2 / 4) ^ 2 * (1 + u) := by
    rw [mul_pow, Real.sq_sqrt hpos.le]
  nlinarith [hsq, mul_nonneg hE hs.le]

theorem gauss_sq_lower_tail {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {n : ℕ} (v : Fin n → NNReal) (X : Fin n → Ω → ℝ)
    (hlaw : ∀ i, HasLaw (X i) (gaussianReal 0 (v i))) (hind : iIndepFun X)
    (hpos : 0 < ∑ i, (v i : ℝ) ^ 2) (t : ℝ) (ht : 0 ≤ t) :
    (volume : Measure Ω).real {ω | ∑ i, (X i ω) ^ 2 ≤ ∑ i, (v i : ℝ) - t}
      ≤ exp (-(t ^ 2) / (4 * ∑ i, (v i : ℝ) ^ 2)) := by
  set V2 := ∑ i, (v i : ℝ) ^ 2 with hV2
  set lam := t / (2 * V2) with hlam
  have hlam0 : 0 ≤ lam := div_nonneg ht (by positivity)
  set Y : Fin n → Ω → ℝ := fun i ω => (X i ω) ^ 2 with hY
  have hmeas : ∀ i, AEMeasurable (Y i) := fun i => (hlaw i).aemeasurable.pow_const 2
  have hYind : iIndepFun Y := hind.comp (fun _ x => x ^ 2) (fun _ => by fun_prop)
  have hfactor : ∀ i, mgf (Y i) volume (-lam) ≤ exp (-lam * v i + lam ^ 2 * (v i : ℝ) ^ 2) := by
    intro i
    have hc := (hlaw i).integral_comp (f := fun x : ℝ => exp (-lam * x ^ 2)) (by fun_prop)
    have hm : mgf (Y i) volume (-lam) = ∫ x, exp (-lam * x ^ 2) ∂(gaussianReal 0 (v i)) := by
      rw [← hc]; rfl
    rw [hm, gauss_laplace_sq (v i) lam hlam0]
    have := inv_sqrt_le_exp (2 * lam * v i) (by positivity)
    have e : -(2 * lam * (v i : ℝ)) / 2 + (2 * lam * v i) ^ 2 / 4 = -lam * v i + lam ^ 2 * (v i : ℝ) ^ 2 := by ring
    rwa [e] at this
  have hint_sum : Integrable (fun ω => exp (-lam * (∑ i, Y i) ω)) := by
    refine Integrable.of_bound (C := 1) ?_ (Filter.Eventually.of_forall fun ω => ?_)
    · have : AEMeasurable (∑ i, Y i) := Finset.aemeasurable_sum _ fun i _ => hmeas i
      exact (this.const_mul (-lam)).exp.aestronglyMeasurable
    · rw [Real.norm_eq_abs, abs_of_pos (exp_pos _)]
      refine Real.exp_le_one_iff.mpr ?_
      have : 0 ≤ (∑ i, Y i) ω := by
        rw [Finset.sum_apply]; exact Finset.sum_nonneg fun i _ => sq_nonneg _
      nlinarith
  have hch := measure_le_le_exp_mul_mgf (μ := volume) (X := ∑ i, Y i) (∑ i, (v i : ℝ) - t)
    (neg_nonpos.mpr hlam0) hint_sum
  rw [hYind.mgf_sum₀ hmeas] at hch
  have hprod : ∏ i ∈ Finset.univ, mgf (Y i) volume (-lam)
      ≤ ∏ i ∈ Finset.univ, exp (-lam * v i + lam ^ 2 * (v i : ℝ) ^ 2) :=
    Finset.prod_le_prod₀ (fun i _ => mgf_nonneg) fun i _ => hfactor i
  rw [← Real.exp_sum] at hprod
  have hset : {ω | ∑ i, (X i ω) ^ 2 ≤ ∑ i, (v i : ℝ) - t} = {ω | (∑ i, Y i) ω ≤ ∑ i, (v i : ℝ) - t} := by
    ext ω; simp [hY, Finset.sum_apply]
  rw [hset]
  refine hch.trans ?_
  calc exp (- -lam * (∑ i, (v i : ℝ) - t)) * ∏ i ∈ Finset.univ, mgf (Y i) volume (-lam)
      ≤ exp (- -lam * (∑ i, (v i : ℝ) - t)) * exp (∑ i, (-lam * v i + lam ^ 2 * (v i : ℝ) ^ 2)) :=
        mul_le_mul_of_nonneg_left hprod (exp_pos _).le
    _ = exp (-lam * t + lam ^ 2 * V2) := by
        rw [← Real.exp_add]
        congr 1
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hV2]
        ring
    _ = exp (-(t ^ 2) / (4 * V2)) := by
        congr 1
        rw [hlam]
        field_simp
        ring

end TensorEngine.Sched3
