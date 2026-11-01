/- Proofs of the generated claim statements of area Soundness (`TensorEngine/Generated/Soundness.lean`, generated
   from `tensor_engine/claims/soundness.py`): the statements are the theorems of `TensorEngine/Soundness/`. -/
import TensorEngine.Generated.Soundness
import TensorEngine.Soundness.K2Step
import TensorEngine.Soundness.Shipped
import TensorEngine.Soundness.Stage1One
import TensorEngine.Soundness.Witness

namespace TensorEngine

theorem soundness_stage1_one_identity_holds : soundness_stage1_one_identity :=
  Soundness.stage1One

theorem soundness_stage1_two_identity_holds : soundness_stage1_two_identity :=
  Soundness.stage1At_two

theorem soundness_init_facts_identity_holds : soundness_init_facts_identity :=
  fun k => ⟨Soundness.deepInit_all k, Soundness.backpropInit_all k, Soundness.backpropDeloc_all k,
    Soundness.nonDeg_all k⟩

theorem soundness_stage1_of_step_identity_holds : soundness_stage1_of_step_identity :=
  ⟨Soundness.stage1Stable_of_coherence, Soundness.stage1At_of_step⟩

theorem soundness_hyp_witness_identity_holds : soundness_hyp_witness_identity :=
  fun _ _ hk x hx c hc ε₀ hε opt => Soundness.hyp_arctan hk x hx c hc ε₀ hε opt

theorem soundness_shipped_xstar_identity_holds : soundness_shipped_xstar_identity :=
  fun k _ S hS => Soundness.shipped_xstar k S hS

end TensorEngine
