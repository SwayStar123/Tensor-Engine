/- The scalar clip `max (-K) (min K x)`: it stays within `K`, fixes `[-K, K]`, is 1-Lipschitz and moves a point by at
   most its size. -/
import Mathlib.Algebra.Order.Group.Abs
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith

namespace TensorEngine.Limits

/-- Clipping to `[-K, K]`. -/
def clip (K x : ℝ) : ℝ := max (-K) (min K x)

/-- Clipping is 1-Lipschitz. -/
theorem clip_lipschitz (K x y : ℝ) : |clip K x - clip K y| ≤ |x - y| := by
  rw [abs_le]
  simp only [clip, max_def, min_def]
  split_ifs <;> constructor <;> linarith [abs_le.1 (le_refl |x - y|)]

/-- Clipping fixes `[-K, K]`. -/
theorem clip_of_abs_le {K x : ℝ} (h : |x| ≤ K) : clip K x = x := by
  rw [abs_le] at h
  simp [clip, min_eq_right h.2, max_eq_right h.1]

/-- Clipping fixes zero. -/
theorem clip_zero {K : ℝ} (hK : 0 ≤ K) : clip K 0 = 0 :=
  clip_of_abs_le (by simpa using hK)

/-- Clipped values lie in `[-K, K]`. -/
theorem abs_clip_le {K : ℝ} (hK : 0 ≤ K) (x : ℝ) : |clip K x| ≤ K := by
  rw [abs_le]
  exact ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩

theorem abs_clip_le_abs {K : ℝ} (hK : 0 ≤ K) (x : ℝ) : |clip K x| ≤ |x| := by
  simpa [clip_zero hK] using clip_lipschitz K x 0

theorem abs_sub_clip_le (K a : ℝ) (hK : 0 ≤ K) : |a - clip K a| ≤ |a| := by
  rw [abs_le]
  rcases le_total a (-K) with h | h
  · simp only [clip]
    rw [min_eq_right (by linarith), max_eq_left h]
    constructor <;> linarith [neg_abs_le a, le_abs_self a, abs_nonneg a]
  · rcases le_total a K with h' | h'
    · simp only [clip]
      rw [min_eq_right h', max_eq_right h]
      constructor <;> linarith [abs_nonneg a]
    · simp only [clip]
      rw [min_eq_left h', max_eq_right (by linarith)]
      constructor <;> linarith [neg_abs_le a, le_abs_self a, abs_nonneg a]

end TensorEngine.Limits
