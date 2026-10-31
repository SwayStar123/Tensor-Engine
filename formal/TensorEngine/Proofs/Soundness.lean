/- Proofs of the generated claim statements of area Soundness (`TensorEngine/Generated/Soundness.lean`, generated
   from `tensor_engine/claims/soundness.py`): the statements are the theorems of `TensorEngine/Soundness/`. -/
import TensorEngine.Generated.Soundness
import TensorEngine.Soundness.Stage1One

namespace TensorEngine

theorem soundness_stage1_one_identity_holds : soundness_stage1_one_identity :=
  Soundness.stage1One

theorem soundness_stage1_of_deep_facts_identity_holds : soundness_stage1_of_deep_facts_identity :=
  fun k hF => Soundness.stage1_of k hF

end TensorEngine
