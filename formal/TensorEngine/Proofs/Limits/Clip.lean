/- Clipping `max (-R) (min R a)` stays within `R` and moves a point by at most its size. -/
import Mathlib.Algebra.Order.Group.Abs
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith

lemma abs_sub_clip_le (R a : ℝ) (hR : 0 ≤ R) : |a - max (-R) (min R a)| ≤ |a| := by
  rw [abs_le]
  rcases le_total a (-R) with h | h
  · rw [min_eq_right (by linarith), max_eq_left h]
    constructor <;> linarith [neg_abs_le a, le_abs_self a, abs_nonneg a]
  · rcases le_total a R with h' | h'
    · rw [min_eq_right h', max_eq_right h]
      constructor <;> linarith [abs_nonneg a]
    · rw [min_eq_left h', max_eq_right (by linarith)]
      constructor <;> linarith [neg_abs_le a, le_abs_self a, abs_nonneg a]

lemma abs_clip_le_R (R a : ℝ) (hR : 0 ≤ R) : |max (-R) (min R a)| ≤ R := by
  rw [abs_le]
  exact ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩
