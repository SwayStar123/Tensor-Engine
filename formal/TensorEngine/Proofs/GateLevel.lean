/- Proofs of the generated claim statements of area GateLevel (`TensorEngine/Generated/GateLevel.lean`, generated from
   `tensor_engine/claims/gate_level.py`): the release gates' finite-sample levels; the proofs and witnesses are in
   `Proofs/GateLevel/*.lean`. -/
import TensorEngine.Proofs.GateLevel.Compose
import TensorEngine.Proofs.GateLevel.DecayBound
import TensorEngine.Proofs.GateLevel.Drift
import TensorEngine.Proofs.GateLevel.Looks
import TensorEngine.Proofs.GateLevel.SignReach

namespace TensorEngine

theorem two_cone_level_identity_holds : two_cone_level_identity := GateLevel.two_cone_level

theorem polar_shift_identity_holds : polar_shift_identity := GateLevel.polar_shift

theorem certified_distance_formula_identity_holds : certified_distance_formula_identity :=
  GateLevel.certified_distance_formula

theorem drift_level_identity_holds : drift_level_identity := GateLevel.drift_level

theorem sequential_drift_level_identity_holds : sequential_drift_level_identity := GateLevel.sequential_drift_level

theorem sign_tail_domination_identity_holds : sign_tail_domination_identity := GateLevel.sign_tail_domination

theorem sign_reach_level_identity_holds : sign_reach_level_identity := GateLevel.sign_reach_level

theorem projected_form_identity_holds : projected_form_identity := GateLevel.projected_form

theorem exact_law_level_identity_holds : exact_law_level_identity := GateLevel.exact_law_level

theorem certified_rejection_level_identity_holds : certified_rejection_level_identity :=
  GateLevel.certified_rejection_level

theorem spent_level_identity_holds : spent_level_identity := GateLevel.spent_level

theorem sequential_rejection_level_identity_holds : sequential_rejection_level_identity :=
  GateLevel.sequential_rejection_level

theorem sequential_exact_level_identity_holds : sequential_exact_level_identity := GateLevel.sequential_exact_level

theorem decay_contrast_null_identity_holds : decay_contrast_null_identity := GateLevel.decay_contrast_null

end TensorEngine
