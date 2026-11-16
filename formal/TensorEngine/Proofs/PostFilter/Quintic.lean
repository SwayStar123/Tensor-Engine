/- The executed quintic's derivative at t = 1/√h as an explicit rational function of h: the chain rule through the
   five iterates, each iterate's square following the polynomial s ↦ s (a + b s + c s²)². -/
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Sqrt

namespace TensorEngine.PostFilter

/-- The quintic p(t) = 3.4445 t - 4.7750 t³ + 2.0315 t⁵. -/
noncomputable def quintic (t : ℝ) : ℝ := 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5

/-- p(t)² as a polynomial in t². -/
noncomputable def quinticSq (s : ℝ) : ℝ := s * (3.4445 + -4.7750 * s + 2.0315 * s ^ 2) ^ 2

/-- p'(t) as a polynomial in t². -/
noncomputable def quinticSlope (s : ℝ) : ℝ := 3.4445 + 3 * -4.7750 * s + 5 * 2.0315 * s ^ 2

lemma quintic_sq (t : ℝ) : quintic t ^ 2 = quinticSq (t ^ 2) := by
  unfold quintic quinticSq
  ring

lemma quintic_iterate_sq (k : ℕ) (t : ℝ) : (quintic^[k] t) ^ 2 = quinticSq^[k] (t ^ 2) := by
  induction k with
  | zero => rfl
  | succ k ih => rw [Function.iterate_succ_apply', Function.iterate_succ_apply', quintic_sq, ih]

lemma hasDerivAt_quintic (t : ℝ) : HasDerivAt quintic (quinticSlope (t ^ 2)) t := by
  have h := (((hasDerivAt_id t).const_mul 3.4445).add
    (((hasDerivAt_pow 3 t).const_mul (-4.7750)))).add ((hasDerivAt_pow 5 t).const_mul 2.0315)
  have hf : quintic = ((fun y => 3.4445 * id y) + fun y => -4.7750 * y ^ 3) + fun y => 2.0315 * y ^ 5 := by
    funext y
    simp [quintic]
  rw [hf]
  refine h.congr_deriv ?_
  simp only [quinticSlope]
  norm_num
  ring

lemma hasDerivAt_quintic_iterate (k : ℕ) (t : ℝ) :
    HasDerivAt (quintic^[k]) (∏ j ∈ Finset.range k, quinticSlope ((quintic^[j] t) ^ 2)) t := by
  induction k with
  | zero => simpa using hasDerivAt_id t
  | succ k ih =>
    rw [Function.iterate_succ', Finset.prod_range_succ, mul_comm]
    exact (hasDerivAt_quintic (quintic^[k] t)).comp t ih

/-- q'(1/√h) for the five-step map q = p⁵ is the product of p' over the iterates, an explicit rational function of
h: the iterate squares are the polynomial iterates of 1/h. -/
lemma hasDerivAt_quintic_five (h : ℝ) (hh : 0 < h) :
    HasDerivAt (quintic^[5])
      (∏ j ∈ Finset.range 5, quinticSlope (quinticSq^[j] (1 / h))) (1 / Real.sqrt h) := by
  have h1 : (1 / Real.sqrt h) ^ 2 = 1 / h := by
    rw [div_pow, Real.sq_sqrt hh.le, one_pow]
  have := hasDerivAt_quintic_iterate 5 (1 / Real.sqrt h)
  simpa only [quintic_iterate_sq, h1] using this

lemma quintic_slope_neg (h : ℝ) (hh : h = 2 ∨ h = 4 ∨ h = 25600) :
    ∏ j ∈ Finset.range 5, quinticSlope (quinticSq^[j] (1 / h)) < 0 := by
  rcases hh with rfl | rfl | rfl <;>
  · simp only [Finset.prod_range_succ, Finset.prod_range_zero, Function.iterate_succ, Function.iterate_zero,
      Function.comp, id, quinticSlope, quinticSq]
    norm_num

lemma quintic_eq (t : ℝ) : quintic t = 34445 / 10000 * t + (-47750 / 10000) * t ^ 3 + 20315 / 10000 * t ^ 5 := by
  unfold quintic
  norm_num

lemma quintic_nonneg {t : ℝ} (h0 : 0 ≤ t) : 0 ≤ quintic t := by
  rw [quintic_eq]
  nlinarith [mul_nonneg h0 (sq_nonneg (t ^ 2 - 4775 / 4063)), mul_nonneg h0 (sq_nonneg t), pow_nonneg h0 3]

lemma quintic_le_linear {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 5 / 4) : quintic t ≤ 3.4445 * t := by
  rw [quintic_eq]
  nlinarith [mul_nonneg (pow_nonneg h0 3) (by nlinarith : (0 : ℝ) ≤ 47750 / 10000 - 20315 / 10000 * t ^ 2)]

lemma quintic_le_five_fourths {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 5 / 4) : quintic t ≤ 5 / 4 := by
  rw [quintic_eq]
  rcases le_total t (121 / 100) with h | h
  · nlinarith [sq_nonneg (t - 5545 / 10000), mul_nonneg h0 (sub_nonneg.2 h), sq_nonneg t,
      mul_nonneg (mul_nonneg h0 h0) (sq_nonneg (t - 5545 / 10000)), mul_nonneg h0 (sq_nonneg (t - 5545 / 10000))]
  · nlinarith [mul_nonneg (sub_nonneg.2 h) (sub_nonneg.2 h1), mul_nonneg (mul_nonneg (sub_nonneg.2 h) (sub_nonneg.2 h1)) h0,
      mul_nonneg (mul_nonneg (sub_nonneg.2 h) (sub_nonneg.2 h1)) (sq_nonneg t), sq_nonneg t, pow_nonneg h0 3]

/-- k steps from [0, 1]: stays in [0, 5/4] and is at most a^k t. -/
lemma quintic_iterate_bound {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 5 / 4) (k : ℕ) :
    0 ≤ quintic^[k] t ∧ quintic^[k] t ≤ 5 / 4 ∧ quintic^[k] t ≤ 3.4445 ^ k * t := by
  induction k with
  | zero => simp [h0, h1]
  | succ k ih =>
    obtain ⟨a0, a1, a2⟩ := ih
    rw [Function.iterate_succ_apply']
    refine ⟨quintic_nonneg a0, quintic_le_five_fourths a0 a1, ?_⟩
    calc quintic (quintic^[k] t) ≤ 3.4445 * quintic^[k] t := quintic_le_linear a0 a1
      _ ≤ 3.4445 * (3.4445 ^ k * t) := by gcongr
      _ = 3.4445 ^ (k + 1) * t := by ring

/-- p(t) / t as a polynomial in t². -/
noncomputable def quinticMul (s : ℝ) : ℝ := 3.4445 + -4.7750 * s + 2.0315 * s ^ 2

lemma quintic_eq_mul (t : ℝ) : quintic t = t * quinticMul (t ^ 2) := by
  unfold quintic quinticMul
  ring

lemma quinticSq_eq (s : ℝ) : quinticSq s = s * quinticMul s ^ 2 := rfl

/-- p^k(t) = t ∏ p(y_j) / y_j, the factors polynomials in the iterated squares. -/
lemma quintic_iterate_eq_mul (k : ℕ) (t : ℝ) :
    quintic^[k] t = t * ∏ j ∈ Finset.range k, quinticMul (quinticSq^[j] (t ^ 2)) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', quintic_eq_mul, Finset.prod_range_succ, ← quintic_iterate_sq, ih]
    ring

lemma hasDerivAt_quintic_five_sqrt (r : ℝ) (hr : 0 < r) :
    HasDerivAt (quintic^[5]) (∏ j ∈ Finset.range 5, quinticSlope (quinticSq^[j] r)) (Real.sqrt r) := by
  have := hasDerivAt_quintic_iterate 5 (Real.sqrt r)
  simpa only [quintic_iterate_sq, Real.sq_sqrt hr.le] using this

/-- h(s) = √s q(√s) has h'(r) = (q(√r)/√r + q'(√r)) / 2, both in exact polynomial form. -/
lemma hasDerivAt_quintic_h (r : ℝ) (hr : 0 < r) :
    HasDerivAt (fun s => Real.sqrt s * quintic^[5] (Real.sqrt s))
      ((∏ j ∈ Finset.range 5, quinticMul (quinticSq^[j] r)
        + ∏ j ∈ Finset.range 5, quinticSlope (quinticSq^[j] r)) / 2) r := by
  have hs := Real.hasDerivAt_sqrt hr.ne'
  have hq := (hasDerivAt_quintic_five_sqrt r hr).comp r hs
  have := hs.mul hq
  refine this.congr_deriv ?_
  have hpos : 0 < Real.sqrt r := Real.sqrt_pos.2 hr
  have h5 := quintic_iterate_eq_mul 5 (Real.sqrt r)
  rw [Real.sq_sqrt hr.le] at h5
  simp only [Function.comp]
  rw [h5]
  field_simp

lemma quintic_h_neg :
    -156672 / 10 ^ 6 < (∏ j ∈ Finset.range 5, quinticMul (quinticSq^[j] (1 / 2 : ℝ))
        + ∏ j ∈ Finset.range 5, quinticSlope (quinticSq^[j] (1 / 2 : ℝ))) / 2 ∧
      (∏ j ∈ Finset.range 5, quinticMul (quinticSq^[j] (1 / 2 : ℝ))
        + ∏ j ∈ Finset.range 5, quinticSlope (quinticSq^[j] (1 / 2 : ℝ))) / 2 < -156670 / 10 ^ 6 := by
  simp only [Finset.prod_range_succ, Finset.prod_range_zero, Function.iterate_succ, Function.iterate_zero,
    Function.comp, id, quinticSlope, quinticMul, quinticSq]
  constructor <;> norm_num

end TensorEngine.PostFilter
