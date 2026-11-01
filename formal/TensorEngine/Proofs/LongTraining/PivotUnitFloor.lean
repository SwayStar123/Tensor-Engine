/- A numerical double-exponential bound on the actual inverse pivot floor. -/
import TensorEngine.Proofs.LongTraining.PivotFloorQuantitative
import TensorEngine.Proofs.LongTraining.PivotUnitCoefficient

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX

lemma exp_le_two_pow_nat {x : ℝ} {n : ℕ} (hx : 2 * x ≤ (n : ℝ)) :
    Real.exp x ≤ (2 : ℝ) ^ n := by
  have hl : (1 / 2 : ℝ) ≤ Real.log 2 := by
    have h := Real.one_sub_inv_le_log_of_pos (by norm_num : (0 : ℝ) < 2)
    norm_num at h ⊢
    exact h
  have heq : (2 : ℝ) ^ n = Real.exp ((n : ℝ) * Real.log 2) := by
    rw [Real.exp_nat_mul, Real.exp_log (by norm_num : (0 : ℝ) < 2)]
  rw [heq]
  apply Real.exp_le_exp.mpr
  nlinarith [mul_le_mul_of_nonneg_left hl (Nat.cast_nonneg (α := ℝ) n)]

/-- The actual unit-rate tanh/logistic floor is bounded below by a fixed-height
elementary expression; in particular no unknown pivots remain on the right. -/
theorem tanh_unit_inverse_pivot_double_exp (T : ℕ) :
    (trainingPivotFloor Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 1 T)⁻¹ ≤
      (2 : ℝ) ^ (2 ^ (500000 * (T + 1) ^ 2)) := by
  let N := (T : ℝ) + 1
  have hN : 1 ≤ N := by dsimp [N]; linarith [Nat.cast_nonneg (α := ℝ) T]
  have hN2 : 1 ≤ N ^ 2 := by nlinarith
  have hf := tanh_trainingPivotFloor_lower_of_coefficients 1 T
    (unitPivotPenalty_one_le T) (unit_forward_coefficient_lower T) (unit_backward_coefficient_lower T)
  have hi : (trainingPivotFloor Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 1 T)⁻¹ ≤
      Real.exp (unitPivotPenalty T * 5 ^ tK T) := by
    have h := (inv_le_inv₀ (trainingPivotFloor_pos _ _ _ _ _) (Real.exp_pos _)).2 hf
    simpa only [neg_mul, Real.exp_neg, inv_inv] using h
  have h5 : (5 : ℝ) ^ tK T ≤ Real.exp (25 * N ^ 2) := by
    have he5 : (5 : ℝ) ≤ Real.exp 5 := by linarith [Real.add_one_le_exp (5 : ℝ)]
    calc
      _ ≤ (Real.exp 5) ^ tK T := pow_le_pow_left₀ (by norm_num) he5 _
      _ = Real.exp ((tK T : ℝ) * 5) := (Real.exp_nat_mul _ _).symm
      _ ≤ _ := Real.exp_le_exp.mpr (by nlinarith [instruction_count_le_five T])
  have hP : unitPivotPenalty T * 5 ^ tK T ≤ Real.exp (200025 * N ^ 2) := by
    calc
      _ ≤ unitPivotPenalty T * Real.exp (25 * N ^ 2) :=
        mul_le_mul_of_nonneg_left h5 (Real.exp_pos _).le
      _ = _ := by unfold unitPivotPenalty; rw [← Real.exp_add]; congr 1; dsimp [N]; ring
  have htwo : 2 * Real.exp (200025 * N ^ 2) ≤ Real.exp (200026 * N ^ 2) := by
    have he : 2 ≤ Real.exp (N ^ 2) := by linarith [Real.add_one_le_exp (N ^ 2)]
    calc
      _ = Real.exp (200025 * N ^ 2) * 2 := by ring
      _ ≤ Real.exp (200025 * N ^ 2) * Real.exp (N ^ 2) :=
        mul_le_mul_of_nonneg_left he (Real.exp_pos _).le
      _ = _ := by rw [← Real.exp_add]; congr 1; ring
  have hpow : Real.exp (200026 * N ^ 2) ≤ (2 : ℝ) ^ (500000 * (T + 1) ^ 2) := by
    apply exp_le_two_pow_nat
    push_cast
    dsimp [N]
    nlinarith [sq_nonneg ((T : ℝ) + 1)]
  refine hi.trans (exp_le_two_pow_nat ?_)
  push_cast
  exact (mul_le_mul_of_nonneg_left hP (by norm_num : (0 : ℝ) ≤ 2)).trans (htwo.trans hpow)

#print axioms tanh_unit_inverse_pivot_double_exp

end TensorEngine.LongTraining
