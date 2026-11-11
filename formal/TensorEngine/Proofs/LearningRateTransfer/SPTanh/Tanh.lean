/- Scalar tanh facts with explicit constants for the SP tanh expansion: d = 1 − tanh² is 1-Lipschitz,
   0 ≤ d ≤ 1, and the first-order Taylor remainder of tanh is at most h². -/
import TensorEngine.Proofs.LearningRateTransfer.Instance.OneStep.Moments
import TensorEngine.Proofs.Programs.General.X.MlpTanh

noncomputable section

namespace TensorEngine.LearningRateTransfer.SPTanh

open Programs.GenX
open Instance (d d_bounds)

lemma sum_tanh_sq_le {n : ℕ} (x : Fin n → ℝ) : ∑ i, Real.tanh (x i) ^ 2 ≤ n :=
  (Finset.sum_le_sum fun i _ => tanh_sq_le_one (x i)).trans_eq (by simp)

lemma sum_tanh_sq_le_sqrt {n : ℕ} (x : Fin n → ℝ) : ∑ i, Real.tanh (x i) ^ 2 ≤ Real.sqrt n ^ 2 :=
  (sum_tanh_sq_le x).trans_eq (Real.sq_sqrt (Nat.cast_nonneg n)).symm

lemma abs_d_sub_le (x y : ℝ) : |d x - d y| ≤ |x - y| := by
  simpa only [one_mul] using abs_sub_le_of_deriv (C := 1) hasDerivAt_dtanh (fun z => by
    have h1 := (Real.abs_tanh_lt_one z).le
    set τ := Real.tanh z
    rw [abs_neg, abs_le]
    constructor <;> nlinarith [abs_le.1 h1, mul_nonneg (by linarith [(abs_le.1 h1).1] : (0 : ℝ) ≤ τ + 1)
      (sq_nonneg (τ - 1 / 2)), mul_nonneg (by linarith [(abs_le.1 h1).2] : (0 : ℝ) ≤ 1 - τ) (sq_nonneg (τ + 1 / 2))]) x y

lemma abs_d_sq_sub_le (x y : ℝ) : |d x ^ 2 - d y ^ 2| ≤ 2 * |x - y| := by
  rw [sq_sub_sq, abs_mul]
  have h : |d x + d y| ≤ 2 := abs_le.2 ⟨by linarith [(d_bounds x).1, (d_bounds y).1], by linarith [(d_bounds x).2, (d_bounds y).2]⟩
  exact mul_le_mul h (abs_d_sub_le x y) (abs_nonneg _) zero_le_two

/-- First-order Taylor remainder of tanh. -/
lemma abs_tanh_add_sub_le (x h : ℝ) : |Real.tanh (x + h) - Real.tanh x - d x * h| ≤ h ^ 2 := by
  have hd : ∀ ξ ∈ Set.uIcc 0 h, HasDerivWithinAt (fun ξ => Real.tanh (x + ξ) - d x * ξ)
      (d (x + ξ) - d x) (Set.uIcc 0 h) ξ := fun ξ _ =>
    (((hasDerivAt_tanh (x + ξ)).comp_const_add x ξ).sub ((hasDerivAt_id ξ).const_mul (d x))).hasDerivWithinAt
      |>.congr_deriv (by simp)
  have hb : ∀ ξ ∈ Set.uIcc 0 h, ‖d (x + ξ) - d x‖ ≤ |h| := fun ξ hξ => by
    rw [Real.norm_eq_abs]
    refine (abs_d_sub_le _ _).trans ?_
    simpa using Set.abs_sub_left_of_mem_uIcc hξ
  have := (convex_uIcc 0 h).norm_image_sub_le_of_norm_hasDerivWithin_le hd hb Set.left_mem_uIcc Set.right_mem_uIcc
  simp only [Real.norm_eq_abs, add_zero, mul_zero, sub_zero] at this
  rw [sq, ← abs_mul_abs_self h, sub_right_comm]
  exact this

end TensorEngine.LearningRateTransfer.SPTanh
