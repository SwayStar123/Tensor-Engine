import TensorEngine.Generated.NormAdam
import TensorEngine.Proofs.NormAdam.Moments

namespace TensorEngine

theorem norm_mlp_adam_moments_executed_identity_holds : norm_mlp_adam_moments_executed_identity := by
  intro c n S₀ h₀ t
  exact Programs.NormAdam.run_moments c S₀ h₀ t

end TensorEngine
