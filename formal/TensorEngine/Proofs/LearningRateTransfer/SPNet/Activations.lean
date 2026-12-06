import TensorEngine.Proofs.Coefficients.ActSups
import TensorEngine.Proofs.LearningRateTransfer.SPNet.Regular

namespace TensorEngine.LearningRateTransfer.SPNet

/-- The executed tanh activation and its VJP satisfy SP regularity. -/
theorem regular_tanh : Regular (fun x : ℝ => Ops.tanhAct x) (fun x : ℝ => Ops.tanhVjp 1 x) := by
  obtain ⟨hderiv, hbound, hlip⟩ := Coefficients.tanh_sups
  refine ⟨fun x => (Real.abs_tanh_lt_one x).le, hderiv, ?_,
    fun x => (le_abs_self _).trans (hbound x), ?_, ?_⟩
  · intro x
    rw [Ops.tanhVjp_real, one_mul]
    exact sub_nonneg.2 (by simpa only [pow_two] using (Real.tanh_sq_lt_one x).le)
  · intro x y
    exact (hlip x y).trans (mul_le_of_le_one_left (abs_nonneg _) (by norm_num))
  · have hzeros : {x : ℝ | Ops.tanhAct x = 0} = {0} := by
      ext x
      simp [Real.tanh_eq_sinh_div_cosh, (Real.cosh_pos x).ne', Real.sinh_eq_zero]
    rw [hzeros]
    exact Set.countable_singleton 0

/-- The executed sigmoid activation and its VJP satisfy SP regularity. -/
theorem regular_sigmoid : Regular (fun x : ℝ => Ops.sigmoid x) (fun x : ℝ => Ops.sigmoidVjp 1 x) := by
  obtain ⟨hderiv, hbound, hlip⟩ := Coefficients.sigmoid_sups
  refine ⟨?_, hderiv, ?_, fun x => ((le_abs_self _).trans (hbound x)).trans (by norm_num), ?_, ?_⟩
  · intro x
    rw [Ops.sigmoid_real, abs_of_pos (Real.sigmoid_pos x)]
    exact (Real.sigmoid_lt_one x).le
  · intro x
    rw [Ops.sigmoidVjp_real, one_mul]
    exact mul_nonneg (sub_nonneg.2 (Real.sigmoid_lt_one x).le) (Real.sigmoid_pos x).le
  · intro x y
    exact (hlip x y).trans (mul_le_of_le_one_left (abs_nonneg _) (by norm_num))
  · have hzeros : {x : ℝ | Ops.sigmoid x = 0} = ∅ := by
      ext x
      simp [Ops.sigmoid_real, (Real.sigmoid_pos x).ne']
    rw [hzeros]
    exact Set.countable_empty

/-- The registry's two SP activations are regular. -/
theorem sp_activations :
    Regular (fun x : ℝ => Ops.tanhAct x) (fun x : ℝ => Ops.tanhVjp 1 x) ∧
    Regular (fun x : ℝ => Ops.sigmoid x) (fun x : ℝ => Ops.sigmoidVjp 1 x) :=
  ⟨regular_tanh, regular_sigmoid⟩

end TensorEngine.LearningRateTransfer.SPNet

#print axioms TensorEngine.LearningRateTransfer.SPNet.sp_activations
