/- Proofs of the generated claim statements of area Soundness (`TensorEngine/Generated/Soundness.lean`, generated
   from `tensor_engine/claims/soundness.py`): the statements are the theorems of `TensorEngine/Soundness/`. -/
import TensorEngine.Generated.Soundness
import TensorEngine.Soundness.Stage1One
import TensorEngine.Soundness.StageK

namespace TensorEngine

theorem soundness_stage1_one_identity_holds : soundness_stage1_one_identity :=
  Soundness.stage1One

theorem soundness_init_facts_identity_holds : soundness_init_facts_identity :=
  fun k => ⟨Soundness.deepInit_all k, Soundness.backpropInit_all k, Soundness.backpropDeloc_all k,
    Soundness.nonDeg_all k⟩

theorem soundness_stage1_of_step_identity_holds : soundness_stage1_of_step_identity :=
  ⟨Soundness.stage1At_of_step, Soundness.stage1At_two⟩

end TensorEngine
