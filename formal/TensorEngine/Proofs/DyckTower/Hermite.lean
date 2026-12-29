import TensorEngine.Proofs.Core.HermiteGauss

open MeasureTheory ProbabilityTheory Finset Polynomial

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open TensorEngine.Core.HermiteGauss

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

/-- Per-step variance ingredient of the population pivot floor (`Pivot.lean`): shifted variance is at least the top
Hermite term. -/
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
