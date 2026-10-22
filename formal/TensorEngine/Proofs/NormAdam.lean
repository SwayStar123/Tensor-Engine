import TensorEngine.Generated.NormAdam
import TensorEngine.Proofs.NormAdam.Construction

namespace TensorEngine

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
