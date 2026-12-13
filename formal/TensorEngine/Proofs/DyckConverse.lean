import TensorEngine.Generated.DyckConverse
import TensorEngine.Proofs.DyckConverse.Converse

namespace TensorEngine

open BorelFeedback.VarDim

theorem vardim_stein_inner_variance_identity_holds : vardim_stein_inner_variance_identity :=
  fun U _ _ T => vardim_stein_inner_variance U T

theorem vardim_stein_downstream_converse_identity_holds : vardim_stein_downstream_converse_identity :=
  fun U _ _ T => vardim_stein_downstream_converse U T

theorem vardim_stein_moving_centre_converse_identity_holds : vardim_stein_moving_centre_converse_identity :=
  fun U _ _ T => vardim_stein_moving_centre_converse U T

theorem vardim_stein_inner_converse_identity_holds : vardim_stein_inner_converse_identity :=
  fun U _ _ T => vardim_stein_inner_converse U T

end TensorEngine
