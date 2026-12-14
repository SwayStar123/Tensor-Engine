import TensorEngine.Proofs.Programs.Stein
import Mathlib.Analysis.Calculus.Deriv.Polynomial
import Mathlib.RingTheory.Polynomial.Hermite.Basic

open MeasureTheory ProbabilityTheory Finset Polynomial

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

private def size (p : ℝ[X]) := ∑ i ∈ range (p.natDegree + 1), |p.coeff i|

private lemma growth {p : ℝ[X]} {A : ℝ} {d : ℕ} (h : size p ≤ A) (hd : p.natDegree ≤ d) (x : ℝ) :
    |p.eval x| ≤ A * (1 + |x|) ^ d := by
  rw [eval_eq_sum_range]
  apply (abs_sum_le_sum_abs ..).trans
  apply le_trans _ (mul_le_mul_of_nonneg_right h (by positivity))
  rw [size, sum_mul]
  refine sum_le_sum fun i hi => ?_
  rw [abs_mul, abs_pow]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
  have := mem_range.mp hi
  exact (pow_le_pow_left₀ (abs_nonneg x) (le_add_of_nonneg_left zero_le_one) i).trans
    (pow_le_pow_right₀ (by simp) (by omega))

private lemma polyInt (p : ℝ[X]) : Integrable (fun x => p.eval x) (gaussianReal 0 1) :=
  ((Limits.integrable_one_add_abs_pow p.natDegree 1).const_mul (size p)).mono'
    p.continuous.aestronglyMeasurable (ae_of_all _ fun x => growth le_rfl le_rfl x)

/-- Mathlib's probabilists' Hermite polynomial over the real coefficient ring. -/
private abbrev hermiteR (m : ℕ) : ℝ[X] := (hermite m).map (Int.castRingHom ℝ)

private lemma hermiteR_succ (m : ℕ) : hermiteR (m + 1) = X * hermiteR m - derivative (hermiteR m) := by
  simp [hermiteR, hermite_succ, derivative_map]

private lemma hermiteR_top (m : ℕ) : (hermiteR m).natDegree = m ∧ (hermiteR m).coeff m = 1 := by
  refine ⟨(natDegree_map_eq_of_injective Int.cast_injective _).trans natDegree_hermite, ?_⟩
  simp [hermiteR, coeff_map, coeff_hermite_self]

private lemma raisePair (p g : ℝ[X]) :
    (∫ x, p.eval x * (X * g - derivative g).eval x ∂gaussianReal 0 1) =
      ∫ x, (derivative p).eval x * g.eval x ∂gaussianReal 0 1 := by
  have he := Programs.stein_gaussianReal 1 ((p*g).hasDerivAt)
    (growth (le_max_left _ (size (derivative (p*g)))) (le_max_left _ (derivative (p*g)).natDegree))
    (growth (le_max_right ..) (le_max_right ..))
  have hi := polyInt (X * (p*g))
  have hj := polyInt (p * derivative g)
  have hk := polyInt (derivative p * g)
  simp only [eval_mul, eval_X, derivative_mul, eval_add, NNReal.coe_one, one_mul] at he hi hj hk
  simp_rw [eval_sub, eval_mul, eval_X, mul_sub]
  have heq (x : ℝ) : p.eval x * (x * g.eval x) = x * (p.eval x * g.eval x) := mul_left_comm ..
  simp_rw [heq]
  rw [integral_add hk hj] at he
  rw [integral_sub hi hj, he, add_sub_cancel_right]

/-- Pairing with the m-th Hermite extracts m! times the top coefficient, even if it happens to vanish. -/
private lemma pairing (m : ℕ) (p : ℝ[X]) (hp : p.natDegree ≤ m) :
    (∫ x, p.eval x * (hermiteR m).eval x ∂gaussianReal 0 1) = m.factorial * p.coeff m := by
  induction m generalizing p with
  | zero =>
    have he := eq_C_of_natDegree_eq_zero (Nat.eq_zero_of_le_zero hp)
    have e (x : ℝ) : p.eval x = p.coeff 0 := by rw [he, eval_C, coeff_C_zero]
    simp [e, hermiteR, hermite_zero]
  | succ m ih =>
    rw [hermiteR_succ, raisePair, ih _ (by
      rw [natDegree_derivative]
      omega), coeff_derivative, Nat.factorial_succ]
    push_cast
    ring

private lemma energy (m : ℕ) (p : ℝ[X]) (hp : p.natDegree ≤ m) :
    (p.coeff m)^2 * m.factorial ≤ ∫ x, (p.eval x)^2 ∂gaussianReal 0 1 := by
  have i₁ := polyInt (p^2)
  have i₂ := (polyInt (p * hermiteR m)).const_mul (2 * p.coeff m)
  have i₃ := (polyInt (hermiteR m * hermiteR m)).const_mul ((p.coeff m)^2)
  simp only [eval_pow, eval_mul] at i₁ i₂ i₃
  have h : 0 ≤ ∫ x, (p.eval x)^2 - 2 * p.coeff m * (p.eval x * (hermiteR m).eval x) +
      (p.coeff m)^2 * ((hermiteR m).eval x * (hermiteR m).eval x) ∂gaussianReal 0 1 := by
    apply integral_nonneg
    intro x
    simp only [Pi.zero_apply]
    nlinarith [sq_nonneg (p.eval x - p.coeff m * (hermiteR m).eval x)]
  rw [integral_add (i₁.sub' i₂) i₃, integral_sub i₁ i₂, integral_const_mul, integral_const_mul,
    pairing m p hp, pairing m _ (hermiteR_top m).1.le, (hermiteR_top m).2] at h
  linarith

/-- Only the scale, not the translation, affects the highest Hermite coordinate. -/
lemma shiftedEnergy (m : ℕ) (p : ℝ[X]) (hp : p.natDegree ≤ m) (b q : ℝ) (hq : 0 < q) :
    (p.coeff m)^2 * m.factorial * q^m ≤ ∫ x, (p.eval (b + √q * x))^2 ∂gaussianReal 0 1 := by
  let g := C b + C (√q) * X
  have hg : g.natDegree = 1 := by
    unfold g
    rw [natDegree_C_add, natDegree_mul_X (by simp [(Real.sqrt_pos.mpr hq).ne']), natDegree_C]
  have hd : (p.comp g).natDegree = p.natDegree := by rw [natDegree_comp, hg, mul_one]
  have hc : (p.comp g).coeff m = p.coeff m * (√q)^m := by
    rcases hp.eq_or_lt with rfl | hl
    · rw [← hd, ← leadingCoeff, hd, leadingCoeff_comp (by omega : g.natDegree ≠ 0)]
      have hgc : g.leadingCoeff = √q := by
        rw [leadingCoeff, hg]
        simp [g]
      rw [hgc, coeff_natDegree]
    rw [coeff_eq_zero_of_natDegree_lt (hd.trans_lt hl), coeff_eq_zero_of_natDegree_lt hl, zero_mul]
  have h := energy m (p.comp g) (hd.trans_le hp)
  rw [hc, mul_pow, pow_right_comm (√q), Real.sq_sqrt hq.le, mul_right_comm] at h
  simpa only [eval_comp, g, eval_add, eval_mul, eval_C, eval_X] using h

/-- Per-step variance ingredient of P479 Lemma 2(2′)(a): shifted variance is at least the top Hermite term. -/
theorem shifted_variance {m : ℕ} (hm : 0 < m) (p : ℝ[X]) (hp : p.natDegree ≤ m) (b q : ℝ) (hq : 0 < q) :
    (p.coeff m)^2 * m.factorial * q^m ≤
      variance (fun x => p.eval (b + √q * x)) (gaussianReal 0 1) := by
  rw [variance_eq_integral (X := fun x => p.eval (b + √q * x))
    (p.continuous.measurable.comp (by fun_prop : Measurable fun x => b + √q * x)).aemeasurable]
  let a := ∫ x, p.eval (b + √q * x) ∂gaussianReal 0 1
  have h := shiftedEnergy m (p - C a)
    ((natDegree_sub_le ..).trans (max_le hp (by simp))) b q hq
  simpa only [coeff_sub, coeff_C, ite_eq_right hm.ne', sub_zero, eval_sub, eval_C] using h

end TensorEngine.BorelFeedback.VarDim.Tower
