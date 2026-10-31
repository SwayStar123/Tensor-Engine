/- Gaussian moments of every order for the Adam step claims (`claims/adam_sde.py`): the recursion
   E y^(p+2) = (p+1) E y^p (integration by parts against the density), and E of a polynomial of degree ≤ 8. -/
import TensorEngine.Proofs.AdamSde.Basic

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.AdamSde

lemma hasDerivAt_pdf (x : ℝ) : HasDerivAt (gaussianPDFReal 0 1) (-x * gaussianPDFReal 0 1 x) x := by
  have h1 : HasDerivAt (fun y : ℝ => -y ^ 2 / 2) (-x) x := by
    have := ((hasDerivAt_pow 2 x).neg).div_const 2
    convert this using 1
    push_cast
    ring
  have h2 := h1.exp.const_mul (Real.sqrt (2 * Real.pi))⁻¹
  have heq : gaussianPDFReal 0 1 = fun y => (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-y ^ 2 / 2) := by
    funext y
    simp [gaussianPDFReal]
  rw [heq]
  convert h2 using 1
  simp
  ring

lemma integrable_pdf_pow (k : ℕ) : Integrable (fun y : ℝ => gaussianPDFReal 0 1 y * y ^ k) := by
  have h : Integrable (fun y : ℝ => y ^ k) (gaussianReal 0 1) := integrable_pow_gauss k
  rw [gaussianReal_of_var_ne_zero 0 one_ne_zero,
    integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF 0 1)
      (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)] at h
  simpa [toReal_gaussianPDF, smul_eq_mul] using h

/-- E y^(p+2) = (p + 1) E y^p. -/
lemma moment_rec (p : ℕ) : ∫ y, y ^ (p + 2) ∂N1 = (p + 1) * ∫ y, y ^ p ∂N1 := by
  have hu : ∀ x : ℝ, HasDerivAt (fun y : ℝ => y ^ (p + 1)) ((p + 1 : ℝ) * x ^ p) x := fun x => by
    simpa using hasDerivAt_pow (p + 1) x
  have hibp := integral_mul_deriv_eq_deriv_mul_of_integrable (A := ℝ) (u := fun y : ℝ => y ^ (p + 1))
    (u' := fun y => (p + 1 : ℝ) * y ^ p) (v := gaussianPDFReal 0 1)
    (v' := fun y => -y * gaussianPDFReal 0 1 y) (fun x _ => hu x) (fun x _ => hasDerivAt_pdf x)
    ?_ ?_ ?_
  · have hl : (fun y : ℝ => y ^ (p + 1) * (-y * gaussianPDFReal 0 1 y)) =
        fun y => -(gaussianPDFReal 0 1 y * y ^ (p + 2)) := by
      funext y
      ring
    have hr : (fun y : ℝ => (p + 1 : ℝ) * y ^ p * gaussianPDFReal 0 1 y) =
        fun y => (p + 1 : ℝ) * (gaussianPDFReal 0 1 y * y ^ p) := by
      funext y
      ring
    simp only [hl, hr, integral_neg, integral_const_mul] at hibp
    rw [integral_gaussianReal_eq_integral_smul one_ne_zero, integral_gaussianReal_eq_integral_smul one_ne_zero]
    simpa using hibp
  · refine (integrable_pdf_pow (p + 2)).neg.congr (Filter.Eventually.of_forall fun y => ?_)
    simp only [Pi.neg_apply, Pi.mul_apply]
    ring
  · refine ((integrable_pdf_pow p).const_mul (p + 1 : ℝ)).congr (Filter.Eventually.of_forall fun y => ?_)
    simp only [Pi.mul_apply]
    ring
  · refine (integrable_pdf_pow (p + 1)).congr (Filter.Eventually.of_forall fun y => ?_)
    simp only [Pi.mul_apply]
    ring

lemma moments : ∫ y, y ^ 5 ∂N1 = 0 ∧ ∫ y, y ^ 6 ∂N1 = 15 ∧ ∫ y, y ^ 7 ∂N1 = 0 ∧ ∫ y, y ^ 8 ∂N1 = 105 := by
  have m5 := moment_rec 3
  have m6 := moment_rec 4
  have m7 := moment_rec 5
  have m8 := moment_rec 6
  have m3 := moment3
  have m4 := moment4
  norm_num at m5 m6 m7 m8
  refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [m5, m6, m7, m8, m3, m4] <;> norm_num

/-- E of a degree-8 polynomial Σ_i A_i y^i under N(0, 1). -/
lemma integral_poly8 (A : Fin 9 → ℝ) :
    ∫ y, ∑ i : Fin 9, A i * y ^ (i : ℕ) ∂N1 = A 0 + A 2 + 3 * A 4 + 15 * A 6 + 105 * A 8 := by
  rw [integral_finsetSum _ fun (i : Fin 9) _ => (integrable_pow_gauss (i : ℕ)).const_mul (A i)]
  simp only [integral_const_mul]
  obtain ⟨m5, m6, m7, m8⟩ := moments
  simp [Fin.sum_univ_succ, moment2, moment3, moment4, m5, m6, m7, m8]
  ring

lemma integrable_poly8 (A : Fin 9 → ℝ) : Integrable (fun y => ∑ i : Fin 9, A i * y ^ (i : ℕ)) N1 :=
  integrable_finsetSum _ fun (i : Fin 9) _ => (integrable_pow_gauss (i : ℕ)).const_mul (A i)

end TensorEngine.AdamSde
