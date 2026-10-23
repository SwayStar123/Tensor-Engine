import TensorEngine.Generated.NormAdam
import TensorEngine.Proofs.NormAdam.Backward

namespace TensorEngine

theorem norm_mlp_adam_backward_row_identity_holds : norm_mlp_adam_backward_row_identity := by
  intro c n T t Ws S hA hμ hDx hτ i
  exact Programs.NormAdamExec.netDAN_eq_dA S hA hμ hDx hτ i


theorem norm_mlp_adam_input_gradient_row_identity_holds :
    norm_mlp_adam_input_gradient_row_identity := by
  intro c n T t Ws S hH hA hμ hDx hτ i
  exact Programs.NormAdamExec.netGradUN_zero_eq S hH hA hμ hDx hτ i

theorem norm_mlp_adam_moments_executed_identity_holds : norm_mlp_adam_moments_executed_identity := by
  intro c n S₀ h₀ t
  exact Programs.NormAdam.run_moments c S₀ h₀ t

theorem norm_mlp_adam_parameters_executed_identity_holds : norm_mlp_adam_parameters_executed_identity := by
  intro c n S₀ t
  exact Programs.NormAdam.run_parameters c S₀ t

theorem norm_mlp_adam_gradient_factorization_identity_holds :
    norm_mlp_adam_gradient_factorization_identity := by
  intro c n S
  exact ⟨Programs.NormAdam.meanSquare_activation c S,
    Programs.NormAdam.gradient_factorization c S⟩

end TensorEngine
