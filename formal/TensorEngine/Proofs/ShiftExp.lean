import TensorEngine.Generated.ShiftExp
import TensorEngine.Proofs.ShiftExp.Gaussian
import TensorEngine.Proofs.ShiftExp.Expectation
import TensorEngine.Proofs.ShiftExp.Monotone
import TensorEngine.Proofs.ShiftExp.MonotoneExpectation
import TensorEngine.Proofs.ShiftExp.Nonvacuity

namespace TensorEngine

theorem shift_activation_lipschitz_identity_holds : shift_activation_lipschitz_identity := by
  rcases activation_derivative_sups_identity_holds with ⟨ht, hs, hi, hg⟩
  exact ⟨⟨ht.1, ht.2.2⟩, ⟨hs.1, hs.2.2⟩, ⟨hi.1, hi.2.2⟩, ⟨hg.1, hg.2.2⟩⟩

theorem shift_gaussian_moments_identity_holds : shift_gaussian_moments_identity := by
  intro τ hτ
  exact ⟨ShiftExp.integral_sq_gaussianReal_scale τ,
    ShiftExp.integral_abs_cube_gaussianReal τ hτ⟩

theorem shift_sgd_expectation_identity_holds : shift_sgd_expectation_identity := by
  intro F F' S2 B c hF hL hm hB hc v τ hτ
  convert ShiftExp.sgd_shift_expectation hF hL hm hB hc v τ hτ using 1 <;> ring

theorem shift_adam_expectation_identity_holds : shift_adam_expectation_identity := by
  intro F F' S2 B k η ε hF hL hm hB hBpos hk hη hε v τ hτ
  convert ShiftExp.adam_shift_expectation hF hL hm hB hBpos k η ε hk hη hε v τ hτ using 1 <;> ring


theorem shift_monotone_pointwise_identity_holds : shift_monotone_pointwise_identity := by
  intro F F' S2 s u m L hF hLip hmono hF' hm hm0 hL
  exact ShiftExp.monotone_shift_pointwise hF hLip hmono hF' s u m L hm hm0 hL

theorem shift_monotone_expectation_identity_holds : shift_monotone_expectation_identity := by
  intro F F' S2 B k η ε L hF hLip hm hF' hB hBpos hk hη hε hL hLη v τ hτ
  convert ShiftExp.monotone_shift_expectation hF hLip hm hF' hB hBpos hk hη hε hL hLη v τ hτ using 1 <;> ring

theorem shift_expectation_nonvacuity_identity_holds : shift_expectation_nonvacuity_identity :=
  ShiftExp.shift_expectation_nonvacuity

end TensorEngine
