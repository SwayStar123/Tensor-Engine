/- Sharp stretched-exponential VarDim concentration and the exact a.s. schedule condition (P444, G9). -/
import TensorEngine.Generated.VardimStretched
import TensorEngine.Proofs.Poincare.Concentration
import TensorEngine.Proofs.VardimRate.LipschitzConcentration

namespace TensorEngine

theorem gaussian_lipschitz_concentration_identity_holds : gaussian_lipschitz_concentration_identity :=
  fun hf hK _ hu => Poincare.lipschitzWith_tail hf hK hu

theorem vardim_forward_stretched_rate_identity_holds : vardim_forward_stretched_rate_identity :=
  fun S _ _ _ _ _ P hf c ψ hψ ε hε => VardimReal.vardim_forward_stretched_rate S P hf c ψ hψ ε hε

theorem vardim_forward_stretched_iff_identity_holds : vardim_forward_stretched_iff_identity :=
  fun D p pψ hD _ hρ n _ hn => VardimReal.vardim_forward_stretched_iff D p pψ hD hρ n hn

theorem vardim_lipschitz_balanced_rate_identity_holds : vardim_lipschitz_balanced_rate_identity :=
  fun S _ _ _ _ _ P hf hR c => VardimRate.vardim_lipschitz_balanced_rate S P hf hR c

theorem vardim_lipschitz_stretched_iff_identity_holds : vardim_lipschitz_stretched_iff_identity :=
  fun _ hρ n _ hn => VardimRate.vardim_lipschitz_stretched_iff hρ n hn

end TensorEngine
