import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.Ring

open Finset

noncomputable section

namespace TensorEngine.Programs

variable {n : ℕ}

/-- A matrix of entry form W_0 − (η/√n) Q acts by W_0 x/√n − η (1/n) Σ_j Q_ij x_j. -/
lemma act_of_entry (η : ℝ) {Wt B Q : Fin n → Fin n → ℝ} (h : ∀ i j, Wt i j = B i j - η / Real.sqrt n * Q i j)
    (x : Fin n → ℝ) (i : Fin n) :
    (∑ j, Wt i j * x j) * (1 / Real.sqrt n) = (∑ j, B i j * x j) * (1 / Real.sqrt n) - η * ((∑ j, Q i j * x j) / n) := by
  have hs : (∑ j, Wt i j * x j) = (∑ j, B i j * x j) - η / Real.sqrt n * ∑ j, Q i j * x j := by
    simp_rw [h, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hsqrt : 1 / Real.sqrt n * (1 / Real.sqrt n) = 1 / (n : ℝ) := by
    rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt (Nat.cast_nonneg _)]
  rw [hs, sub_mul, div_eq_mul_one_div (∑ j, Q i j * x j), ← hsqrt]
  ring

/-- Its transposed action. -/
lemma actT_of_entry (η : ℝ) {Wt B Q : Fin n → Fin n → ℝ} (h : ∀ i j, Wt i j = B i j - η / Real.sqrt n * Q i j)
    (y : Fin n → ℝ) (j : Fin n) :
    (∑ l, y l * Wt l j) * (1 / Real.sqrt n) = (∑ l, y l * B l j) * (1 / Real.sqrt n) - η * ((∑ l, Q l j * y l) / n) := by
  simpa only [mul_comm] using act_of_entry η (Wt := fun j i => Wt i j)
    (B := fun j i => B i j) (Q := fun j i => Q i j) (fun j i => h i j) y j

end TensorEngine.Programs
