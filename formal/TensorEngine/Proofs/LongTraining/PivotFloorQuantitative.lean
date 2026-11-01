/- A closed elementary lower bound on the actual tanh/logistic training pivot floor. -/
import TensorEngine.Proofs.LongTraining.PivotRecurrence
import TensorEngine.Proofs.LongTraining.PivotBoundsInitial
import TensorEngine.Proofs.LongTraining.PivotForwardCoefficient
import TensorEngine.Proofs.LongTraining.PivotBackwardCoefficient

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX

lemma min_one_pow_four_le_sq {x : ℝ} (hx : 0 ≤ x) : (min 1 x) ^ 4 ≤ x ^ 2 := by
  have h0 : 0 ≤ min 1 x := le_min (by norm_num) hx
  have h1 : min 1 x ≤ 1 := min_le_left _ _
  have hx' : min 1 x ≤ x := min_le_right _ _
  have hsq : (min 1 x) ^ 2 ≤ x ^ 2 := (sq_le_sq₀ h0 hx).2 hx'
  have hsq1 : (min 1 x) ^ 2 ≤ 1 := by nlinarith
  have h4 : (min 1 x) ^ 4 = ((min 1 x) ^ 2) ^ 2 := by ring
  rw [h4]
  nlinarith [sq_nonneg (min 1 x)]

/-- The integrated fresh-coordinate estimates control every actual program
pivot, including the fresh placeholder instructions. -/
theorem tanh_trainingPivotFloor_lower_of_coefficients (η : ℝ) (T : ℕ) {P : ℝ}
    (hP : 1 ≤ P)
    (hF : Real.exp (-(2 * P)) ≤ forwardPivotCoefficient η T)
    (hB : Real.exp (-(2 * P)) ≤ backwardPivotCoefficient η T) :
    Real.exp (-P * 5 ^ tK T) ≤
      trainingPivotFloor Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T := by
  apply finitePivotFloor_exp_lower_of_previous (by linarith)
    (fun k _ => trainingPivot_nonneg _ _ _ _ _ _)
  intro k hk
  by_cases hW : isW T k
  · rcases (isW_iff T).mp hW with ⟨t, rfl⟩ | ⟨t, ht, rfl⟩
    · have htT : t ≤ T := by
        have h := stepOf_le_of_lt_tK hk
        simpa only [stepOf_fIdx] using h
      cases t with
      | zero =>
        left
        exact (Real.exp_le_exp.mpr (by linarith)).trans (first_forward_pivot_sq_lower η T)
      | succ t =>
        right
        refine ⟨bIdx T t, bIdx_lt_fIdx_succ T t, ?_⟩
        have hp := trainingPivot_nonneg Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (bIdx T t)
        exact (mul_le_mul hF (min_one_pow_four_le_sq hp) (by positivity)
          ((Real.exp_pos _).le.trans hF)).trans (forward_pivot_coefficient_lower η htT)
    · right
      refine ⟨fIdx T t, fIdx_lt_bIdx T t, ?_⟩
      have hp := trainingPivot_nonneg Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (fIdx T t)
      have hpow := pow_le_pow_left₀ (le_min (by norm_num) hp) (min_le_right 1 _) 4
      exact (mul_le_mul hB hpow (by positivity) ((Real.exp_pos _).le.trans hB)).trans
        (tanh_backward_pivot_sq_lower η ht)
  · left
    rw [trainingPivot_nonW_eq_one _ _ _ _ _ hk hW, one_pow]
    exact Real.exp_le_one_iff.mpr (by linarith)

/-- Explicit logarithmic penalty, involving only the displayed activation,
physical-moment and Gaussian interval constants. -/
def trainingPivotPenalty (η : ℝ) (T : ℕ) : ℝ :=
  1 + |Real.log (forwardPivotCoefficient η T)| + |Real.log (backwardPivotCoefficient η T)|

lemma trainingPivotPenalty_one_le (η : ℝ) (T : ℕ) : 1 ≤ trainingPivotPenalty η T := by
  unfold trainingPivotPenalty
  linarith [abs_nonneg (Real.log (forwardPivotCoefficient η T)),
    abs_nonneg (Real.log (backwardPivotCoefficient η T))]

/-- A quantitative floor for the Gaussian tanh/logistic MLP at every finite
horizon and every fixed nonzero learning rate. -/
theorem tanh_trainingPivotFloor_elementary_lower {η : ℝ} (hη : η ≠ 0) (T : ℕ) :
    Real.exp (-trainingPivotPenalty η T * 5 ^ tK T) ≤
      trainingPivotFloor Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T := by
  apply tanh_trainingPivotFloor_lower_of_coefficients η T (trainingPivotPenalty_one_le η T)
  · rw [← Real.exp_log (forwardPivotCoefficient_pos hη T)]
    apply Real.exp_le_exp.mpr
    unfold trainingPivotPenalty
    linarith [neg_le_abs (Real.log (forwardPivotCoefficient η T)),
      abs_nonneg (Real.log (forwardPivotCoefficient η T)), abs_nonneg (Real.log (backwardPivotCoefficient η T))]
  · rw [← Real.exp_log (backwardPivotCoefficient_pos η T)]
    apply Real.exp_le_exp.mpr
    unfold trainingPivotPenalty
    linarith [neg_le_abs (Real.log (backwardPivotCoefficient η T)),
      abs_nonneg (Real.log (forwardPivotCoefficient η T)), abs_nonneg (Real.log (backwardPivotCoefficient η T))]

theorem tanh_trainingPivotFloor_inverse_upper {η : ℝ} (hη : η ≠ 0) (T : ℕ) :
    (trainingPivotFloor Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)⁻¹ ≤
      Real.exp (trainingPivotPenalty η T * 5 ^ tK T) := by
  have h := inv_le_inv₀ (trainingPivotFloor_pos _ _ _ _ _) (Real.exp_pos _) |>.2
    (tanh_trainingPivotFloor_elementary_lower hη T)
  simpa only [Real.exp_neg, inv_inv, neg_mul] using h

#print axioms tanh_trainingPivotFloor_elementary_lower
#print axioms tanh_trainingPivotFloor_inverse_upper

end TensorEngine.LongTraining
