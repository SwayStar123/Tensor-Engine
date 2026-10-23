/- The causal softmax row over ℝ: its derivative along any differentiable curve of scores (the Jacobian-vector product
   `Ops.causalSoftmaxBackRow`, which is symmetric), and that it is Lipschitz in the scores (constant 2, sup norm). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionBasic
import TensorEngine.Proofs.Limits.Defs

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

open Ops

/-- The derivative of the softmax row along a differentiable curve of scores. -/
theorem softmaxRow_hasDerivAt_curve {S : ℕ} (q k : Fin S) (sf : Fin S → ℝ → ℝ) (ds : Fin S → ℝ) {x₀ : ℝ}
    (hs : ∀ j, HasDerivAt (sf j) (ds j) x₀) :
    HasDerivAt (fun t => causalSoftmaxRow q (fun j => sf j t) k)
      (causalSoftmaxBackRow q (fun j => sf j x₀) ds k) x₀ := by
  have hfun : (fun t => causalSoftmaxRow q (fun j => sf j t) k)
      = fun t => (if k ≤ q then Real.exp (sf k t) else 0) / ∑ j, (if j ≤ q then Real.exp (sf j t) else 0) := by
    funext t
    rw [causalSoftmaxRow_eq]
    split_ifs <;> simp
  rw [hfun]
  have hD : ∀ j : Fin S, HasDerivAt (fun t => if j ≤ q then Real.exp (sf j t) else 0)
      (if j ≤ q then Real.exp (sf j x₀) * ds j else 0) x₀ := by
    intro j
    by_cases hj : j ≤ q
    · simp only [hj, if_true]
      exact (hs j).exp
    · simp only [hj, if_false]
      exact hasDerivAt_const _ _
  have hZ : 0 < ∑ j, (if j ≤ q then Real.exp (sf j x₀) else 0) :=
    lt_of_lt_of_le (by simpa using Real.exp_pos (sf q x₀))
      (Finset.single_le_sum (f := fun j => if j ≤ q then Real.exp (sf j x₀) else 0)
        (fun j _ => by split_ifs <;> positivity) (Finset.mem_univ q))
  have hd := (hD k).div (HasDerivAt.fun_sum fun j _ => hD j) hZ.ne'
  convert hd using 1
  set Z := ∑ j, (if j ≤ q then Real.exp (sf j x₀) else 0) with hZdef
  rw [causalSoftmaxBackRow_apply]
  have hrow : ∀ j, causalSoftmaxRow q (fun j => sf j x₀) j = (if j ≤ q then Real.exp (sf j x₀) else 0) / Z := by
    intro j
    rw [causalSoftmaxRow_eq]
    split_ifs <;> simp [hZdef]
  simp only [hrow]
  have hc : ∑ j, ds j * ((if j ≤ q then Real.exp (sf j x₀) else 0) / Z)
      = (∑ j, if j ≤ q then Real.exp (sf j x₀) * ds j else 0) / Z := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    split_ifs <;> ring
  rw [hc]
  by_cases hk : k ≤ q
  · simp only [hk, if_true]
    field_simp
  · simp [hk]

variable {S : ℕ}

/-- The derivative of the softmax row is bounded by 2 ‖ds‖. -/
lemma softmaxBack_abs_le (q k : Fin S) (s ds : Fin S → ℝ) : |causalSoftmaxBackRow q s ds k| ≤ 2 * ‖ds‖ := by
  rw [causalSoftmaxBackRow_apply]
  have hP0 : ∀ j, 0 ≤ causalSoftmaxRow q s j := fun j => causalSoftmaxRow_nonneg q s j
  have hP1 : ∑ j, causalSoftmaxRow q s j = 1 := causalSoftmaxRow_sum q s
  have hPk : causalSoftmaxRow q s k ≤ 1 :=
    hP1 ▸ Finset.single_le_sum (f := fun j => causalSoftmaxRow q s j) (fun j _ => hP0 j) (Finset.mem_univ k)
  have hds : ∀ j, |ds j| ≤ ‖ds‖ := fun j => by
    have := norm_le_pi_norm ds j
    simpa [Real.norm_eq_abs] using this
  have hsum : |∑ j, ds j * causalSoftmaxRow q s j| ≤ ‖ds‖ := by
    calc |∑ j, ds j * causalSoftmaxRow q s j| ≤ ∑ j, |ds j * causalSoftmaxRow q s j| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ j, |ds j| * causalSoftmaxRow q s j := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [abs_mul, abs_of_nonneg (hP0 j)]
      _ ≤ ∑ j, ‖ds‖ * causalSoftmaxRow q s j :=
          Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_right (hds j) (hP0 j)
      _ = ‖ds‖ := by rw [← Finset.mul_sum, hP1, mul_one]
  have hdk : |ds k - ∑ j, ds j * causalSoftmaxRow q s j| ≤ 2 * ‖ds‖ := by
    calc |ds k - ∑ j, ds j * causalSoftmaxRow q s j| ≤ |ds k| + |∑ j, ds j * causalSoftmaxRow q s j| :=
          abs_sub _ _
      _ ≤ 2 * ‖ds‖ := by linarith [hds k]
  rw [abs_mul, abs_of_nonneg (hP0 k)]
  calc causalSoftmaxRow q s k * |ds k - ∑ j, ds j * causalSoftmaxRow q s j|
      ≤ 1 * (2 * ‖ds‖) := mul_le_mul hPk hdk (abs_nonneg _) zero_le_one
    _ = 2 * ‖ds‖ := one_mul _

/-- The softmax row is 2-Lipschitz in the scores (sup norm). -/
theorem softmaxRow_lip (q k : Fin S) (u u' : Fin S → ℝ) :
    |causalSoftmaxRow q u' k - causalSoftmaxRow q u k| ≤ 2 * ‖u' - u‖ := by
  set ds := u' - u with hds
  have hline : ∀ x : ℝ, HasDerivAt (fun t => causalSoftmaxRow q (fun j => u j + t * ds j) k)
      (causalSoftmaxBackRow q (fun j => u j + x * ds j) ds k) x := fun x =>
    softmaxRow_hasDerivAt_curve q k (fun j t => u j + t * ds j) ds fun j => by
      simpa using ((hasDerivAt_id x).mul_const (ds j)).const_add (u j)
  have h := norm_image_sub_le_of_norm_deriv_le_segment_01'
    (f := fun t => causalSoftmaxRow q (fun j => u j + t * ds j) k)
    (f' := fun x => causalSoftmaxBackRow q (fun j => u j + x * ds j) ds k) (C := 2 * ‖ds‖)
    (fun x _ => (hline x).hasDerivWithinAt) (fun x _ => by
      rw [Real.norm_eq_abs]
      exact softmaxBack_abs_le q k _ ds)
  have e1 : (fun j => u j + (1 : ℝ) * ds j) = u' := by
    funext j
    simp [hds]
  have e0 : (fun j => u j + (0 : ℝ) * ds j) = u := by
    funext j
    simp
  simp only [e1, e0, Real.norm_eq_abs] at h
  exact h

/-- Pseudo-Lipschitz of degree 0. -/
theorem softmaxRow_pl (q k : Fin S) :
    TensorEngine.Limits.PseudoLipschitz (fun s : Fin S → ℝ => causalSoftmaxRow q s k) 2 0 := fun u u' => by
  simp only [pow_zero, mul_one]
  exact softmaxRow_lip q k u' u

end TensorEngine.Programs.AttnNet
