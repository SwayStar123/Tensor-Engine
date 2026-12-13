import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Basic.Real.Basic

open Finset

/-- A pointwise bound on the gap controls the difference of the averages, even for empty rows. -/
lemma TensorEngine.abs_avg_sub_le {n : ℕ} {f g D : Fin n → ℝ} (h : ∀ i, |f i - g i| ≤ D i) :
    |(∑ i, f i) / n - (∑ i, g i) / n| ≤ (∑ i, D i) / n := by
  rw [← sub_div, abs_div, Nat.abs_cast, ← sum_sub_distrib]
  exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => h i)) (Nat.cast_nonneg n)
