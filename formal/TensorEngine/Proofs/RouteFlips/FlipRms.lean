/-
This file proves the deterministic token RMS law and the truncated-moment bound.
They are the strongest portions of the requested RMS results that require no
measure-theoretic choice of conditional expectation.  The conditional-probability
identity and expert-contrast estimate are therefore left unstated rather than
encoded with unjustified measurability or non-vacuousness assumptions.
-/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Field

namespace TensorEngine.RouteFlips

open scoped BigOperators

/-- Pointwise flip bounds yield the square-root law for a finite token batch. -/
theorem token_flip_rms_bounds {T : ℕ} (hT : 0 < T) (J : Fin T → ℝ)
    (flip : Finset (Fin T)) (jLower jUpper : ℝ)
    (hjLower : 0 ≤ jLower) (hjUpper : 0 ≤ jUpper)
    (hoff : ∀ t ∉ flip, J t = 0)
    (hon : ∀ t ∈ flip, jLower ≤ |J t| ∧ |J t| ≤ jUpper) :
    jLower * Real.sqrt (flip.card / (T : ℝ)) ≤
        Real.sqrt ((∑ t, (J t) ^ 2) / T) ∧
      Real.sqrt ((∑ t, (J t) ^ 2) / T) ≤
        jUpper * Real.sqrt (flip.card / (T : ℝ)) := by
  have hsum : ∑ t, (J t) ^ 2 = ∑ t ∈ flip, (J t) ^ 2 := by
    symm
    apply Finset.sum_subset (Finset.subset_univ flip)
    intro t _ ht
    simp [hoff t ht]
  have hlo : (flip.card : ℝ) * jLower ^ 2 ≤ ∑ t ∈ flip, (J t) ^ 2 := by
    have h : ∑ _t ∈ flip, jLower ^ 2 ≤ ∑ t ∈ flip, (J t) ^ 2 := by
      apply Finset.sum_le_sum
      intro t ht
      have h := (sq_le_sq₀ hjLower (abs_nonneg (J t))).2 (hon t ht).1
      calc
        jLower ^ 2 ≤ |J t| ^ 2 := h
        _ = J t ^ 2 := sq_abs (J t)
    simpa [Finset.sum_const, nsmul_eq_mul] using h
  have hhi : ∑ t ∈ flip, (J t) ^ 2 ≤ (flip.card : ℝ) * jUpper ^ 2 := by
    have h : ∑ t ∈ flip, (J t) ^ 2 ≤ ∑ _t ∈ flip, jUpper ^ 2 := by
      apply Finset.sum_le_sum
      intro t ht
      have h := (sq_le_sq₀ (abs_nonneg (J t)) hjUpper).2 (hon t ht).2
      calc
        J t ^ 2 = |J t| ^ 2 := (sq_abs (J t)).symm
        _ ≤ jUpper ^ 2 := h
    simpa [Finset.sum_const, nsmul_eq_mul] using h
  rw [hsum]
  constructor
  · rw [← Real.sqrt_sq hjLower]
    rw [← Real.sqrt_mul (sq_nonneg jLower)]
    apply Real.sqrt_le_sqrt
    have := div_le_div_of_nonneg_right hlo (by positivity : 0 ≤ (T : ℝ))
    convert this using 1
    field_simp
  · rw [← Real.sqrt_sq hjUpper]
    rw [← Real.sqrt_mul (sq_nonneg jUpper)]
    apply Real.sqrt_le_sqrt
    have := div_le_div_of_nonneg_right hhi (by positivity : 0 ≤ (T : ℝ))
    convert this using 1
    field_simp


end TensorEngine.RouteFlips
