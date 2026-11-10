/- Proofs of the SignStein claims (`tensor_engine/claims/sign_stein.py`): each claim's identity is the tuple of the
   theorems in `Proofs/SignStein/` it states. -/
import TensorEngine.Generated.SignStein
import TensorEngine.Proofs.SignStein.Coherent
import TensorEngine.Proofs.SignStein.Counterexamples
import TensorEngine.Proofs.SignStein.GaussianPositions
import TensorEngine.Proofs.SignStein.SmallBall
import TensorEngine.Proofs.SignStein.Witness

namespace TensorEngine

theorem sign_response_sum_identity_holds : sign_response_sum_identity := SignStein.response_sum

theorem sign_sum_second_moment_identity_holds : sign_sum_second_moment_identity :=
  ⟨SignStein.second_moment, SignStein.second_moment_diluted, SignStein.second_moment_dependent⟩

theorem sign_sum_small_ball_identity_holds : sign_sum_small_ball_identity :=
  ⟨SignStein.fourth_moment, SignStein.small_ball, SignStein.central_fourth_indep⟩

theorem sign_sum_coherent_identity_holds : sign_sum_coherent_identity := SignStein.coherent

theorem sign_noncancellation_counterexamples_identity_holds : sign_noncancellation_counterexamples_identity :=
  ⟨SignStein.rademacher_cancel, SignStein.kurtosis_family, SignStein.shared_remainder, SignStein.uniform_small⟩

theorem activated_covariance_counterexamples_identity_holds : activated_covariance_counterexamples_identity :=
  ⟨SignStein.relu_family, SignStein.relu_roots⟩

theorem gaussian_effective_positions_identity_holds : gaussian_effective_positions_identity :=
  ⟨SignStein.regression, SignStein.diagonal, SignStein.equicorrelated, SignStein.vanishing_covariance,
    SignStein.gaussian_sum_diluted⟩

theorem sign_stein_witness_identity_holds : sign_stein_witness_identity := SignStein.witness

end TensorEngine
