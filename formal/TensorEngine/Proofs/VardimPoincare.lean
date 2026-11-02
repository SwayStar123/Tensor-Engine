/- Gaussian Poincare for Lipschitz functions, the even-moment recursion and the linear witness. -/
import TensorEngine.Generated.VardimPoincare
import TensorEngine.Proofs.Poincare.Moments
import TensorEngine.Proofs.Poincare.Witness

namespace TensorEngine

theorem gaussian_poincare_lipschitz_identity_holds : gaussian_poincare_lipschitz_identity :=
  fun hF => Poincare.gaussian_poincare_lipschitz hF

theorem gaussian_lipschitz_moment_identity_holds : gaussian_lipschitz_moment_identity :=
  fun hK _ hF r hr => Poincare.gaussian_lipschitz_moment hK hF r hr

theorem gaussian_poincare_witness_identity_holds : gaussian_poincare_witness_identity :=
  fun n _ hK => ⟨Poincare.euclLip_linear hK, Poincare.gvar_linear n _⟩

end TensorEngine
