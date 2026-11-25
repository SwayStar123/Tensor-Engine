/- Proofs of the generated claim statements of area TP4ClassCert (the MLP+SGD certificate run through the rule model). -/
import TensorEngine.Generated.TP4ClassCert

namespace TensorEngine

theorem tp4_certified_optimum_identity_holds : tp4_certified_optimum_identity :=
  let h := TP4Class.MlpSgd.certified_optimum
  ⟨h.1, h.2.1, h.2.2.1⟩

theorem tp4_feasible_without_max_init_identity_holds : tp4_feasible_without_max_init_identity :=
  TP4Class.MlpSgd.feasible_without_max_init

end TensorEngine
