/- Proofs of area NormChange (`Generated/NormChange.lean`): the core lemmas are in `NormChange/`. -/
import TensorEngine.Generated.NormChange
import TensorEngine.Proofs.NormChange.Normalize
import TensorEngine.Proofs.NormChange.RmsNorm

namespace TensorEngine

theorem normalize_sub_le_identity_holds : normalize_sub_le_identity := by
  unfold normalize_sub_le_identity
  intro E _ _ a b
  exact NormChange.normalize_sub_le a b

theorem rms_norm_change_either_input_identity_holds : rms_norm_change_either_input_identity := by
  unfold rms_norm_change_either_input_identity
  intro n eps x x' heps
  exact NormChange.meanSquare_rmsnorm_sub_le n heps x x'

end TensorEngine
