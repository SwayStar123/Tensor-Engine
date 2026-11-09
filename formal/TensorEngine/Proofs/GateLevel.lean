/- Proofs of the generated claim statements of area GateLevel (`TensorEngine/Generated/GateLevel.lean`, generated from
   `tensor_engine/claims/gate_level.py`): the release gates' finite-sample levels; the proofs and witnesses are in
   `Proofs/GateLevel/*.lean`. -/
import TensorEngine.Proofs.GateLevel.Certificate
import TensorEngine.Proofs.GateLevel.Drift
import TensorEngine.Proofs.GateLevel.SignTail
import TensorEngine.Proofs.GateLevel.TwoCone

namespace TensorEngine

theorem two_cone_level_identity_holds : two_cone_level_identity := GateLevel.two_cone_level

theorem polar_shift_identity_holds : polar_shift_identity := GateLevel.polar_shift

theorem certified_distance_formula_identity_holds : certified_distance_formula_identity :=
  GateLevel.certified_distance_formula

theorem drift_level_identity_holds : drift_level_identity := GateLevel.drift_level

theorem sign_tail_domination_identity_holds : sign_tail_domination_identity := GateLevel.sign_tail_domination

end TensorEngine
