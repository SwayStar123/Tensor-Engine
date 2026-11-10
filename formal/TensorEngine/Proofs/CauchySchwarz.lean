/- The aligned gain's bounds in mean squares, for every vector: the generated statements write the gain K^r with r
   computed from the claim's coefficients and constants, so each proof supplies `r = 2`. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

namespace TensorEngine

/-- Cauchy-Schwarz over one inner product: (Σ x y)² ≤ K² ms(x) ms(y), K² written K^r. -/
theorem sq_sum_mul_le_rpow_ms (K : ℕ) (r : ℝ) (hr : r = 2) (x y : Fin K → ℝ) :
    (∑ j, x j * y j) ^ 2 ≤ (K : ℝ) ^ r * ((∑ j, x j ^ 2) / K) * ((∑ j, y j ^ 2) / K) := by
  rcases Nat.eq_zero_or_pos K with rfl | hK
  · simp
  have hK' : (K : ℝ) ≠ 0 := by positivity
  rw [hr, Real.rpow_two, show (K : ℝ) ^ 2 * ((∑ j, x j ^ 2) / K) * ((∑ j, y j ^ 2) / K)
      = (∑ j, x j ^ 2) * ∑ j, y j ^ 2 by field_simp]
  exact Finset.sum_mul_sq_le_sq_mul_sq _ _ _

/-- The aligned sum bounds any: (Σ x)² ≤ K² ms(x), K² written K^r. -/
theorem sq_sum_le_rpow_ms (K : ℕ) (r : ℝ) (hr : r = 2) (x : Fin K → ℝ) :
    (∑ j, x j) ^ 2 ≤ (K : ℝ) ^ r * ((∑ j, x j ^ 2) / K) := by
  have h := sq_sum_mul_le_rpow_ms K r hr x fun _ => 1
  rcases Nat.eq_zero_or_pos K with rfl | hK
  · simp
  have hK' : (K : ℝ) ≠ 0 := by positivity
  simp only [mul_one, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, div_self hK']
    at h
  simpa using h

end TensorEngine
