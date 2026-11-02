/- Scalar tanh facts with explicit constants for the SP tanh expansion: tanh and d = 1 − tanh² are 1-Lipschitz,
   0 ≤ d ≤ 1, and the first-order Taylor remainder of tanh is at most h². -/
import TensorEngine.Proofs.LearningRateTransfer.SPTanh.Net
import TensorEngine.Proofs.Programs.General.X.MlpTanh
import TensorEngine.Proofs.Routing

noncomputable section

namespace TensorEngine.LearningRateTransfer.SPTanh

open Programs.GenX

lemma d_nonneg (x : ℝ) : 0 ≤ d x := sub_nonneg.2 (tanh_sq_le_one x)

lemma d_le_one (x : ℝ) : d x ≤ 1 := sub_le_self _ (sq_nonneg _)

lemma abs_d_le_one (x : ℝ) : |d x| ≤ 1 := abs_le.2 ⟨by linarith [d_nonneg x], d_le_one x⟩

/-- A function on ℝ whose derivative is bounded by 1 is 1-Lipschitz. -/
private lemma abs_sub_le_of_deriv_one {f f' : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) (hb : ∀ x, |f' x| ≤ 1)
    (x y : ℝ) : |f x - f y| ≤ |x - y| := by
  simpa using RoutingProofs.abs_sub_le_of_deriv hf hb x y

lemma sum_tanh_sq_le {n : ℕ} (x : Fin n → ℝ) : ∑ i, Real.tanh (x i) ^ 2 ≤ n :=
  (Finset.sum_le_sum fun i _ => tanh_sq_le_one (x i)).trans_eq (by simp)

lemma sum_tanh_sq_le_sqrt {n : ℕ} (x : Fin n → ℝ) : ∑ i, Real.tanh (x i) ^ 2 ≤ Real.sqrt n ^ 2 :=
  (sum_tanh_sq_le x).trans_eq (Real.sq_sqrt (Nat.cast_nonneg n)).symm

lemma abs_tanh_sub_le (x y : ℝ) : |Real.tanh x - Real.tanh y| ≤ |x - y| :=
  abs_sub_le_of_deriv_one hasDerivAt_tanh abs_d_le_one x y

lemma abs_d_sub_le (x y : ℝ) : |d x - d y| ≤ |x - y| := by
  refine abs_sub_le_of_deriv_one hasDerivAt_dtanh (fun z => ?_) x y
  have h1 := (Real.abs_tanh_lt_one z).le
  set τ := Real.tanh z
  rw [abs_neg, abs_le]
  constructor <;> nlinarith [abs_le.1 h1, mul_nonneg (by linarith [(abs_le.1 h1).1] : (0 : ℝ) ≤ τ + 1)
    (sq_nonneg (τ - 1 / 2)), mul_nonneg (by linarith [(abs_le.1 h1).2] : (0 : ℝ) ≤ 1 - τ) (sq_nonneg (τ + 1 / 2))]

lemma abs_d_sq_sub_le (x y : ℝ) : |d x ^ 2 - d y ^ 2| ≤ 2 * |x - y| := by
  rw [sq_sub_sq, abs_mul]
  have h : |d x + d y| ≤ 2 := abs_le.2 ⟨by linarith [d_nonneg x, d_nonneg y], by linarith [d_le_one x, d_le_one y]⟩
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
