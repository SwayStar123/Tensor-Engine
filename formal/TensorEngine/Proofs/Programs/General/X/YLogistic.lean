/- The derivative of the logistic loss with a label: per-sample loss derivatives of labelled batches. -/
import TensorEngine.Proofs.Programs.General.X.MlpT

noncomputable section

namespace TensorEngine.Programs.GenX

/-- ℓ'(f) of the logistic loss with label y: ℓ(f) = log(1 + e^(−y f)), ℓ'(f) = y · dlogistic(y f). -/
def ylogistic (y f : ℝ) : ℝ := y * dlogistic (y * f)

lemma lip_ylogistic (y : ℝ) : Lip (ylogistic y) := by
  obtain ⟨L, hL0, hL⟩ := lip_dlogistic
  refine ⟨|y| * L * |y|, by positivity, fun f f' => ?_⟩
  unfold ylogistic
  rw [← mul_sub, abs_mul]
  have h := hL (y * f) (y * f')
  rw [← mul_sub, abs_mul] at h
  calc |y| * |dlogistic (y * f) - dlogistic (y * f')| ≤ |y| * (L * (|y| * |f - f'|)) :=
        mul_le_mul_of_nonneg_left h (abs_nonneg _)
    _ = |y| * L * |y| * |f - f'| := by ring

lemma ylogistic_ne_zero {y : ℝ} (hy : y ≠ 0) (f : ℝ) : ylogistic y f ≠ 0 := by
  obtain ⟨-, -, -, hdl, -⟩ := tanh_logistic_T_hyps
  exact mul_ne_zero hy (hdl _)

end TensorEngine.Programs.GenX
