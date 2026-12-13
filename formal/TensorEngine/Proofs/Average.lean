import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Basic.Real.Basic

open Finset

/-- A pointwise bound on the gap controls the difference of the averages, even for empty rows. -/
lemma TensorEngine.abs_avg_sub_le {n : ℕ} {f g D : Fin n → ℝ} (h : ∀ i, |f i - g i| ≤ D i) :
    |(∑ i, f i) / n - (∑ i, g i) / n| ≤ (∑ i, D i) / n := by
  rw [← sub_div, abs_div, Nat.abs_cast, ← sum_sub_distrib]
  exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => h i)) (Nat.cast_nonneg n)

/-- Rows within D of reference rows move the average by at most the average of D. -/
lemma TensorEngine.abs_avg_sub_le_add {n : ℕ} {f g D : Fin n → ℝ} (h : ∀ i, |f i - g i| ≤ D i) (c : ℝ) :
    |(∑ i, f i) / n - c| ≤ (∑ i, D i) / n + |(∑ i, g i) / n - c| :=
  (abs_sub_le _ ((∑ i, g i) / n) _).trans (add_le_add_left (TensorEngine.abs_avg_sub_le h) _)
