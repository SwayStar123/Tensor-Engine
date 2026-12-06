import Mathlib.Analysis.Calculus.Deriv.Shift
import TensorEngine.Proofs.ElementwiseBasic

namespace TensorEngine.LearningRateTransfer.SPNet

/-- Scalar activation bounds for the SP expansion. -/
structure Regular (φ d : ℝ → ℝ) : Prop where
  abs_le_one : ∀ x, |φ x| ≤ 1
  hasDerivAt : ∀ x, HasDerivAt φ (d x) x
  d_nonneg : ∀ x, 0 ≤ d x
  d_le_one : ∀ x, d x ≤ 1
  abs_d_sub_le : ∀ x y, |d x - d y| ≤ |x - y|
  countable_zeros : {x | φ x = 0}.Countable

namespace Regular

variable {φ d : ℝ → ℝ} (hφ : Regular φ d)
include hφ

lemma abs_d_le_one (x : ℝ) : |d x| ≤ 1 := by
  rw [abs_of_nonneg (hφ.d_nonneg x)]
  exact hφ.d_le_one x

lemma continuous : Continuous φ := continuous_iff_continuousAt.2 fun x => (hφ.hasDerivAt x).continuousAt

lemma continuous_d : Continuous d := by
  have hd : LipschitzWith 1 d := LipschitzWith.of_dist_le_mul fun x y => by
    simpa [Real.dist_eq] using hφ.abs_d_sub_le x y
  exact hd.continuous

lemma abs_sub_le (x y : ℝ) : |φ x - φ y| ≤ |x - y| := by
  simpa only [one_mul] using abs_sub_le_of_deriv (C := 1) hφ.hasDerivAt hφ.abs_d_le_one x y

lemma sq_le_one (x : ℝ) : φ x ^ 2 ≤ 1 := by
  nlinarith [hφ.abs_le_one x, sq_abs (φ x),
    mul_nonneg (abs_nonneg (φ x)) (sub_nonneg.2 (hφ.abs_le_one x))]

lemma d_sq_le_one (x : ℝ) : d x ^ 2 ≤ 1 := by
  nlinarith [hφ.d_nonneg x, hφ.d_le_one x, mul_nonneg (hφ.d_nonneg x) (sub_nonneg.2 (hφ.d_le_one x))]

omit hφ in
private lemma abs_sq_sub_le {a b e : ℝ} (ha : |a| ≤ 1) (hb : |b| ≤ 1) (hab : |a - b| ≤ e) :
    |a ^ 2 - b ^ 2| ≤ 2 * e := by
  rw [sq_sub_sq, abs_mul]
  have hs : |a + b| ≤ 2 := (abs_add_le a b).trans (by linarith)
  exact mul_le_mul hs hab (abs_nonneg _) zero_le_two

lemma abs_act_sq_sub_le (x y : ℝ) : |φ x ^ 2 - φ y ^ 2| ≤ 2 * |x - y| :=
  abs_sq_sub_le (hφ.abs_le_one x) (hφ.abs_le_one y) (hφ.abs_sub_le x y)

lemma abs_d_sq_sub_le (x y : ℝ) : |d x ^ 2 - d y ^ 2| ≤ 2 * |x - y| :=
  abs_sq_sub_le (hφ.abs_d_le_one x) (hφ.abs_d_le_one y) (hφ.abs_d_sub_le x y)

/-- First-order Taylor remainder. -/
lemma abs_add_sub_le (x h : ℝ) : |φ (x + h) - φ x - d x * h| ≤ h ^ 2 := by
  have hd : ∀ ξ ∈ Set.uIcc 0 h, HasDerivWithinAt (fun ξ => φ (x + ξ) - d x * ξ)
      (d (x + ξ) - d x) (Set.uIcc 0 h) ξ := fun ξ _ =>
    (((hφ.hasDerivAt (x + ξ)).comp_const_add x ξ).sub ((hasDerivAt_id ξ).const_mul (d x))).hasDerivWithinAt
      |>.congr_deriv (by simp)
  have hb : ∀ ξ ∈ Set.uIcc 0 h, ‖d (x + ξ) - d x‖ ≤ |h| := fun ξ hξ => by
    rw [Real.norm_eq_abs]
    refine (hφ.abs_d_sub_le _ _).trans ?_
    simpa using Set.abs_sub_left_of_mem_uIcc hξ
  have := (convex_uIcc 0 h).norm_image_sub_le_of_norm_hasDerivWithin_le hd hb Set.left_mem_uIcc Set.right_mem_uIcc
  simp only [Real.norm_eq_abs, add_zero, mul_zero, sub_zero] at this
  rw [sq, ← abs_mul_abs_self h, sub_right_comm]
  exact this

open Finset in
lemma sum_act_sq_le {n : ℕ} (x : Fin n → ℝ) : ∑ i, φ (x i) ^ 2 ≤ n :=
  (Finset.sum_le_sum fun i _ => hφ.sq_le_one (x i)).trans_eq (by simp)

end Regular

end TensorEngine.LearningRateTransfer.SPNet
