/- Exponential Taylor remainder and Gaussian exponential moments for polynomial-growth tests. -/
import Mathlib.Algebra.Order.Star.Real
import Mathlib.MeasureTheory.Order.Group.Lattice
import TensorEngine.Proofs.VardimRate.BetaStar.Truncation
import TensorEngine.Proofs.GaussPi

open MeasureTheory ProbabilityTheory Finset
open scoped NNReal ENNReal

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs

/-- Global quadratic remainder bound for the real exponential. -/
lemma exp_le_one_add_add_sq_mul_exp_abs (x : ℝ) :
    Real.exp x ≤ 1 + x + x ^ 2 * Real.exp |x| := by
  refine (BetaStar.exp_quadratic x).trans ?_
  gcongr
  exact mul_le_of_le_one_left (sq_nonneg _) (by norm_num)

/-- `exp (x² / 4)` is integrable under the standard 1D Gaussian `N(0, 1)`. -/
private lemma integrable_exp_quarter_sq_gaussianReal :
    Integrable (fun x : ℝ => Real.exp ((1 / 4 : ℝ) * x ^ 2)) (gaussianReal 0 1) := by
  rw [gaussianReal_of_var_ne_zero 0 one_ne_zero,
    integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF 0 1)
      (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)]
  have h : (fun x : ℝ => (gaussianPDF 0 1 x).toReal • Real.exp ((1 / 4 : ℝ) * x ^ 2)) =
      fun x => (Real.sqrt (2 * Real.pi * 1))⁻¹ * Real.exp (-(1 / 4 : ℝ) * x ^ 2) := by
    funext x
    rw [toReal_gaussianPDF, gaussianPDFReal, smul_eq_mul, NNReal.coe_one, sub_zero, mul_assoc,
      ← Real.exp_add, show -x ^ 2 / (2 * (1 : ℝ)) + (1 / 4 : ℝ) * x ^ 2 = -(1 / 4 : ℝ) * x ^ 2 by ring]
  rw [h]
  exact (integrable_exp_neg_mul_sq (by norm_num : (0 : ℝ) < 1 / 4)).const_mul _

/-- `exp (‖u‖² / 4)` is integrable under the standard Gaussian vector law `N(0, I_k)`. -/
private lemma integrable_exp_quarter_norm_sq_stdPi (k : ℕ) :
    Integrable (fun u : Fin k → ℝ => Real.exp ((1 / 4 : ℝ) * ‖u‖ ^ 2)) (stdPi k) := by
  have hprod : Integrable (fun u : Fin k → ℝ => ∏ i : Fin k, Real.exp ((1 / 4 : ℝ) * u i ^ 2)) (stdPi k) :=
    Integrable.fintype_prod (μ := fun _ : Fin k => gaussianReal 0 1)
      (f := fun _ x => Real.exp ((1 / 4 : ℝ) * x ^ 2)) fun _ => integrable_exp_quarter_sq_gaussianReal
  have hm : Continuous fun u : Fin k → ℝ => Real.exp ((1 / 4 : ℝ) * ‖u‖ ^ 2) :=
    Real.continuous_exp.comp (continuous_const.mul (continuous_norm.pow 2))
  refine hprod.mono' hm.aestronglyMeasurable (Filter.Eventually.of_forall fun u => ?_)
  rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), ← Real.exp_sum, ← Finset.mul_sum]
  refine Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left ?_ (by norm_num))
  -- Bound the sup norm squared by the sum of squared coordinates.
  have hnorm : ‖u‖ ≤ Real.sqrt (∑ i : Fin k, u i ^ 2) := by
    refine (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).2 fun i => ?_
    rw [Real.norm_eq_abs]
    exact Real.abs_le_sqrt (Finset.single_le_sum (fun j _ => sq_nonneg (u j)) (Finset.mem_univ i))
  calc
    ‖u‖ ^ 2 ≤ Real.sqrt (∑ i : Fin k, u i ^ 2) ^ 2 := pow_le_pow_left₀ (norm_nonneg u) hnorm 2
    _ = ∑ i : Fin k, u i ^ 2 := Real.sq_sqrt (Finset.sum_nonneg fun i _ => sq_nonneg (u i))

/-- A function of growth degree `q + 1` of a standard Gaussian vector has a finite `exp (a |f|^α)` moment at
    `α = min 1 (2 / (q + 1))`. -/
theorem integrable_exp_rpow_of_growth {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) {A : ℝ} {q : ℕ}
    (hg : ∀ u, |f u| ≤ A * (1 + ‖u‖) ^ (q + 1)) :
    ∃ a > (0 : ℝ), Integrable (fun u => Real.exp (a * |f u| ^ min 1 (2 / ((q : ℝ) + 1)))) (stdPi k) := by
  let α := min (1 : ℝ) (2 / ((q : ℝ) + 1))
  have hq : (0 : ℝ) < (q : ℝ) + 1 := by positivity
  have hα0 : 0 < α := lt_min zero_lt_one (div_pos zero_lt_two hq)
  have hαq : α * ((q : ℝ) + 1) ≤ 2 := by
    calc
      α * ((q : ℝ) + 1) ≤ (2 / ((q : ℝ) + 1)) * ((q : ℝ) + 1) :=
        mul_le_mul_of_nonneg_right (min_le_right _ _) hq.le
      _ = 2 := div_mul_cancel₀ 2 hq.ne'
  let A' := max A 0 ^ α
  have hA' : 0 ≤ A' := Real.rpow_nonneg (le_max_right A 0) α
  let a := (1 / 4 : ℝ) / (2 * A' + 1)
  have ha0 : 0 < a := div_pos (by norm_num) (by positivity)
  have haA' : a * (2 * A') ≤ 1 / 4 := by
    have hdenom : (0 : ℝ) < 2 * A' + 1 := by positivity
    calc
      a * (2 * A') ≤ a * (2 * A' + 1) := mul_le_mul_of_nonneg_left (le_add_of_nonneg_right zero_le_one) ha0.le
      _ = 1 / 4 := div_mul_cancel₀ (1 / 4 : ℝ) hdenom.ne'
  refine ⟨a, ha0, ?_⟩
  have hf_meas : Measurable fun u => Real.exp (a * |f u| ^ α) :=
    Real.measurable_exp.comp (((continuous_abs.rpow_const fun _ => Or.inr hα0.le).measurable.comp hf).const_mul a)
  refine ((integrable_exp_quarter_norm_sq_stdPi k).const_mul (Real.exp (2 * a * A'))).mono'
    hf_meas.aestronglyMeasurable (Filter.Eventually.of_forall fun u => ?_)
  rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), ← Real.exp_add]
  refine Real.exp_le_exp.2 ?_
  -- Raise the polynomial growth bound to power α ≤ 2 / (q + 1), giving at most quadratic growth.
  have hpow_le : |f u| ^ α ≤ 2 * A' * (1 + ‖u‖ ^ 2) := by
    have h1 : 1 ≤ 1 + ‖u‖ := le_add_of_nonneg_right (norm_nonneg u)
    have hquad : (1 + ‖u‖) ^ (2 : ℕ) ≤ 2 * (1 + ‖u‖ ^ 2) := by nlinarith [sq_nonneg (1 - ‖u‖)]
    calc
      |f u| ^ α ≤ (max A 0 * (1 + ‖u‖) ^ (q + 1)) ^ α :=
        Real.rpow_le_rpow (abs_nonneg _)
          ((hg u).trans (mul_le_mul_of_nonneg_right (le_max_left A 0) (by positivity))) hα0.le
      _ = A' * ((1 + ‖u‖) ^ (q + 1)) ^ α := Real.mul_rpow (le_max_right A 0) (by positivity)
      _ = A' * (1 + ‖u‖) ^ (((q + 1 : ℕ) : ℝ) * α) := by
        rw [← Real.rpow_natCast (1 + ‖u‖) (q + 1), ← Real.rpow_mul (add_nonneg zero_le_one (norm_nonneg u))]
      _ ≤ A' * (1 + ‖u‖) ^ (2 : ℝ) := by
        refine mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le h1 ?_) hA'
        rw [Nat.cast_add, Nat.cast_one, mul_comm]
        exact hαq
      _ = A' * (1 + ‖u‖) ^ (2 : ℕ) := by rw [Real.rpow_two]
      _ ≤ A' * (2 * (1 + ‖u‖ ^ 2)) := mul_le_mul_of_nonneg_left hquad hA'
      _ = 2 * A' * (1 + ‖u‖ ^ 2) := by ring
  calc
    a * |f u| ^ α ≤ a * (2 * A' * (1 + ‖u‖ ^ 2)) := mul_le_mul_of_nonneg_left hpow_le ha0.le
    _ = 2 * a * A' + a * (2 * A') * ‖u‖ ^ 2 := by ring
    _ ≤ 2 * a * A' + (1 / 4 : ℝ) * ‖u‖ ^ 2 :=
      add_le_add le_rfl (mul_le_mul_of_nonneg_right haA' (sq_nonneg ‖u‖))

end TensorEngine.VardimReal.Forward
