/- The third and fourth moments of N(0, v), from derivatives of its moment generating function. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Moments.MGFAnalytic

open MeasureTheory ProbabilityTheory NNReal

namespace TensorEngine

lemma gauss_deriv_step (v : ℝ) (p p' : ℝ → ℝ) (hp : ∀ t, HasDerivAt p (p' t) t) :
    deriv (fun t => p t * Real.exp (v * t ^ 2 / 2)) =
      fun t => (p' t + v * t * p t) * Real.exp (v * t ^ 2 / 2) := by
  funext t
  have h1 : HasDerivAt (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) (v * t * Real.exp (v * t ^ 2 / 2)) t := by
    have := ((hasDerivAt_pow 2 t).const_mul v |>.div_const 2).exp
    convert this using 1
    simp; ring
  exact ((hp t).mul h1).deriv.trans (by ring)

/-- Derivatives of exp(v t²/2) at 0: the 2nd is v, the 3rd 0, the 4th 3 v². -/
lemma gauss_mgf_deriv (v : ℝ) :
    iteratedDeriv 4 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) 0 = 3 * v ^ 2 ∧
    iteratedDeriv 3 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) 0 = 0 ∧
    iteratedDeriv 2 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) 0 = v := by
  have d0 : iteratedDeriv 0 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) =
      fun t => 1 * Real.exp (v * t ^ 2 / 2) := by funext t; simp
  have d1 : iteratedDeriv 1 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) =
      fun t => (v * t) * Real.exp (v * t ^ 2 / 2) := by
    rw [iteratedDeriv_succ, d0, gauss_deriv_step v (fun _ => 1) (fun _ => 0) (fun t => hasDerivAt_const t 1)]
    funext t; ring
  have d2 : iteratedDeriv 2 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) =
      fun t => (v + v ^ 2 * t ^ 2) * Real.exp (v * t ^ 2 / 2) := by
    rw [iteratedDeriv_succ, d1, gauss_deriv_step v (fun t => v * t) (fun _ => v)
      (fun t => by simpa using (hasDerivAt_id t).const_mul v)]
    funext t; ring
  have d3 : iteratedDeriv 3 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) =
      fun t => (3 * v ^ 2 * t + v ^ 3 * t ^ 3) * Real.exp (v * t ^ 2 / 2) := by
    rw [iteratedDeriv_succ, d2, gauss_deriv_step v (fun t => v + v ^ 2 * t ^ 2) (fun t => 2 * v ^ 2 * t)
      (fun t => by
        have := ((hasDerivAt_pow 2 t).const_mul (v ^ 2)).const_add v
        convert this using 1; simp; ring)]
    funext t; ring
  have d4 : iteratedDeriv 4 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) =
      fun t => (3 * v ^ 2 + 6 * v ^ 3 * t ^ 2 + v ^ 4 * t ^ 4) * Real.exp (v * t ^ 2 / 2) := by
    rw [iteratedDeriv_succ, d3, gauss_deriv_step v (fun t => 3 * v ^ 2 * t + v ^ 3 * t ^ 3)
      (fun t => 3 * v ^ 2 + 3 * v ^ 3 * t ^ 2)
      (fun t => by
        have := ((hasDerivAt_id t).const_mul (3 * v ^ 2)).add ((hasDerivAt_pow 3 t).const_mul (v ^ 3))
        convert this using 1
        · funext y; simp
        · simp; ring)]
    funext t; ring
  refine ⟨?_, ?_, ?_⟩
  · rw [d4]; simp
  · rw [d3]; simp
  · rw [d2]; simp

/-- Moments of N(0, v): E x⁴ = 3 v², E x³ = 0. -/
lemma gaussian_moments (v : ℝ≥0) :
    ∫ x, x ^ 4 ∂gaussianReal 0 v = 3 * (v : ℝ) ^ 2 ∧ ∫ x, x ^ 3 ∂gaussianReal 0 v = 0 := by
  have hint : (0 : ℝ) ∈ interior (integrableExpSet id (gaussianReal 0 v)) := by
    rw [integrableExpSet_id_gaussianReal]; simp
  have hmgf : mgf id (gaussianReal 0 v) = fun t => Real.exp ((v : ℝ) * t ^ 2 / 2) := by
    rw [mgf_id_gaussianReal]; funext t; simp
  have h4 := iteratedDeriv_mgf_zero hint 4
  have h3 := iteratedDeriv_mgf_zero hint 3
  rw [hmgf] at h4 h3
  obtain ⟨a4, a3, -⟩ := gauss_mgf_deriv (v : ℝ)
  refine ⟨?_, ?_⟩
  · have := h4.symm.trans a4
    simpa using this
  · have := h3.symm.trans a3
    simpa using this

end TensorEngine
