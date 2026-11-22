/- The lower tail of the mean relu of m iid standard Gaussians (Chernoff): P(Σ_j relu(g_j) ≤ m / 32) ≤ exp(-m / 40).
   E exp(-relu g) ≤ 15/16 from the symmetry of the Gaussian and exp(-t) ≤ 1 - t²/2 + t⁴/8 (t ≥ 0); the product law
   factorises the exponential moment of the sum. -/
import Mathlib.MeasureTheory.Integral.Pi
import TensorEngine.Ops.Elementwise
import TensorEngine.Proofs.GaussPi
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Rates.Gaussian

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

theorem exp_neg_le_quartic {t : ℝ} (ht : 0 ≤ t) : Real.exp (-t) ≤ 1 - t ^ 2 / 2 + t ^ 4 / 8 := by
  have hq := Real.quadratic_le_exp_of_nonneg ht
  have hpos : 0 < 1 + t + t ^ 2 / 2 := by positivity
  have h5 : 0 ≤ 8 - 2 * t ^ 3 + t ^ 5 := by
    rcases le_total t (3 / 2) with h | h
    · have := pow_le_pow_left₀ ht h 3
      have := pow_nonneg ht 5
      linarith
    · have h3 := pow_nonneg ht 3
      have : 0 ≤ t ^ 3 * (t ^ 2 - 2) := mul_nonneg h3 (by nlinarith)
      nlinarith
  have hprod : 1 ≤ (1 - t ^ 2 / 2 + t ^ 4 / 8) * (1 + t + t ^ 2 / 2) := by
    have e : (1 - t ^ 2 / 2 + t ^ 4 / 8) * (1 + t + t ^ 2 / 2)
        = 1 + t / 16 * (2 * (t ^ 2 - 2) ^ 2 + (8 - 2 * t ^ 3 + t ^ 5)) := by ring
    rw [e]
    have : 0 ≤ t / 16 * (2 * (t ^ 2 - 2) ^ 2 + (8 - 2 * t ^ 3 + t ^ 5)) := by positivity
    linarith
  rw [Real.exp_neg]
  calc (Real.exp t)⁻¹ ≤ (1 + t + t ^ 2 / 2)⁻¹ := inv_anti₀ hpos hq
    _ ≤ 1 - t ^ 2 / 2 + t ^ 4 / 8 := by
      rw [inv_le_iff_one_le_mul₀ hpos]
      exact hprod

/-- E exp(-relu g) ≤ 15/16 for a standard Gaussian g. -/
theorem integral_exp_neg_relu_le : ∫ x, Real.exp (-Ops.relu x) ∂gaussianReal 0 1 ≤ 15 / 16 := by
  have hm : ∀ s : ℝ, Measurable fun x : ℝ => Real.exp (-Ops.relu (s * x)) := fun s => by
    unfold Ops.relu
    fun_prop
  have hint : ∀ s : ℝ, Integrable (fun x : ℝ => Real.exp (-Ops.relu (s * x))) (gaussianReal 0 1) := fun s =>
    (integrable_const (1 : ℝ)).mono' (hm s).aestronglyMeasurable (Filter.Eventually.of_forall fun x => by
      rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), Real.exp_le_one_iff, neg_nonpos]
      exact le_max_right _ _)
  have hneg : ∫ x, Real.exp (-Ops.relu (-1 * x)) ∂gaussianReal 0 1 = ∫ x, Real.exp (-Ops.relu (1 * x)) ∂gaussianReal 0 1 := by
    have := integral_map (μ := gaussianReal 0 1) (φ := fun x : ℝ => -x) (f := fun x => Real.exp (-Ops.relu (1 * x)))
      (by fun_prop) (hm 1).aestronglyMeasurable
    rw [gaussianReal_map_neg, neg_zero] at this
    rw [this]
    simp
  have h4 : Integrable (fun x : ℝ => x ^ 4) (gaussianReal 0 1) :=
    (Limits.integrable_abs_pow_gaussian 4 1).mono' (measurable_id.pow_const 4).aestronglyMeasurable
      (Filter.Eventually.of_forall fun z => by simp)
  have hpoly : Integrable (fun x : ℝ => 2 - x ^ 2 / 2 + x ^ 4 / 8) (gaussianReal 0 1) :=
    ((integrable_const (2 : ℝ)).sub (Rates.integrable_sq_std.div_const 2)).add (h4.div_const 8)
  have hpt : ∀ x : ℝ, Real.exp (-Ops.relu (1 * x)) + Real.exp (-Ops.relu (-1 * x)) ≤ 2 - x ^ 2 / 2 + x ^ 4 / 8 := fun x => by
    have h := exp_neg_le_quartic (abs_nonneg x)
    rw [sq_abs, show |x| ^ 4 = x ^ 4 from by rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, pow_mul, sq_abs]] at h
    unfold Ops.relu
    rcases le_total x 0 with hx | hx
    · rw [abs_of_nonpos hx] at h
      simp only [one_mul, neg_one_mul, max_eq_right hx, max_eq_left (neg_nonneg.2 hx), neg_zero, Real.exp_zero]
      linarith
    · rw [abs_of_nonneg hx] at h
      simp only [one_mul, neg_one_mul, max_eq_left hx, max_eq_right (neg_nonpos.2 hx), neg_zero, Real.exp_zero]
      linarith
  have hsum := integral_mono ((hint 1).add (hint (-1))) hpoly hpt
  simp only [Pi.add_apply] at hsum
  rw [integral_add (hint 1) (hint (-1)), hneg] at hsum
  have e : ∫ x : ℝ, (2 - x ^ 2 / 2 + x ^ 4 / 8) ∂gaussianReal 0 1 = 15 / 8 := by
    have e1 := integral_add (f := fun x : ℝ => 2 - x ^ 2 / 2) (g := fun x : ℝ => x ^ 4 / 8)
      ((integrable_const (2 : ℝ)).sub (Rates.integrable_sq_std.div_const 2)) (h4.div_const 8)
    have e2 := integral_sub (f := fun _ : ℝ => (2 : ℝ)) (g := fun x : ℝ => x ^ 2 / 2) (integrable_const (2 : ℝ))
      (Rates.integrable_sq_std.div_const 2)
    rw [e1, e2, integral_div, integral_div, Rates.integral_sq_std, Limits.integral_pow_four_gaussianReal]
    simp
    norm_num
  rw [e] at hsum
  simp only [one_mul] at hsum
  linarith

/-- **The lower tail of the mean relu**: for g ~ N(0, I_m), P(Σ_j relu(g_j) ≤ m / 32) ≤ exp(-m / 40). -/
theorem stdPi_relu_tail (m : ℕ) :
    (Programs.stdPi m).real {g | ∑ j, Ops.relu (g j) ≤ (m : ℝ) / 32} ≤ Real.exp (-((m : ℝ) / 40)) := by
  set φ := ∫ x, Real.exp (-Ops.relu x) ∂gaussianReal 0 1 with hφ
  have hφ0 : 0 ≤ φ := integral_nonneg fun x => (Real.exp_pos _).le
  have hprod : ∫ g, Real.exp (-∑ j, Ops.relu (g j)) ∂Programs.stdPi m = φ ^ m := by
    have e : (fun g : Fin m → ℝ => Real.exp (-∑ j, Ops.relu (g j))) = fun g => ∏ j, Real.exp (-Ops.relu (g j)) := by
      funext g
      rw [← Real.exp_sum, Finset.sum_neg_distrib]
    rw [e]
    unfold Programs.stdPi
    rw [integral_fintype_prod_eq_prod (f := fun _ x => Real.exp (-Ops.relu x))]
    simp [hφ]
  have hmeas : Measurable fun g : Fin m → ℝ => Real.exp (-∑ j, Ops.relu (g j)) := by
    unfold Ops.relu
    fun_prop
  have hint : Integrable (fun g : Fin m → ℝ => Real.exp (-∑ j, Ops.relu (g j))) (Programs.stdPi m) :=
    (integrable_const (1 : ℝ)).mono' hmeas.aestronglyMeasurable (Filter.Eventually.of_forall fun g => by
      rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), Real.exp_le_one_iff, neg_nonpos]
      exact Finset.sum_nonneg fun j _ => le_max_right _ _)
  have hmk := mul_meas_ge_le_integral_of_nonneg (μ := Programs.stdPi m)
    (Filter.Eventually.of_forall fun g => (Real.exp_pos (-∑ j, Ops.relu (g j))).le) hint (Real.exp (-((m : ℝ) / 32)))
  have hset : {g : Fin m → ℝ | ∑ j, Ops.relu (g j) ≤ (m : ℝ) / 32}
      = {g | Real.exp (-((m : ℝ) / 32)) ≤ Real.exp (-∑ j, Ops.relu (g j))} := by
    ext g
    simp only [Set.mem_ofPred_eq, Real.exp_le_exp, neg_le_neg_iff]
  rw [hset]
  rw [hprod] at hmk
  have hbase : φ ≤ Real.exp (-(9 / 160)) :=
    integral_exp_neg_relu_le.trans (by
      have := Real.add_one_le_exp (-(9 / 160 : ℝ))
      linarith)
  have hpow : φ ^ m ≤ Real.exp (-(9 / 160) * m) := by
    rw [mul_comm, Real.exp_nat_mul]
    exact pow_le_pow_left₀ hφ0 hbase m
  have hpos := Real.exp_pos (-((m : ℝ) / 32))
  rw [← le_div_iff₀' hpos] at hmk
  refine hmk.trans ?_
  rw [div_le_iff₀ hpos, ← Real.exp_add]
  refine hpow.trans (le_of_eq ?_)
  congr 1
  ring

end TensorEngine.Rules.TrainedDeep
