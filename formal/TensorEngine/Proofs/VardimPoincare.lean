/- Gaussian Poincare for Lipschitz functions, the even-moment recursion, the restricted-event moment bound and the
   linear witness, under `stdGaussian E`. -/
import TensorEngine.Generated.VardimPoincare
import TensorEngine.Proofs.Poincare.StdGaussian

namespace TensorEngine

theorem gaussian_poincare_lipschitz_identity_holds : gaussian_poincare_lipschitz_identity :=
  fun hf => Poincare.variance_le_of_lipschitzWith hf

theorem gaussian_lipschitz_moment_identity_holds : gaussian_lipschitz_moment_identity :=
  fun hf r hr => Poincare.integral_centered_pow_le_of_lipschitzWith hf r hr

theorem restricted_event_lipschitz_moment_identity_holds : restricted_event_lipschitz_moment_identity :=
  fun hS hS0 hf r hr => Poincare.integral_indicator_centered_pow_le_of_lipschitzOnWith hS hS0 hf r hr

theorem gaussian_poincare_witness_identity_holds : gaussian_poincare_witness_identity :=
  fun he K => Poincare.lipschitzWith_inner_variance_eq he K

end TensorEngine
