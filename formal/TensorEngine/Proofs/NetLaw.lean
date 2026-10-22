import TensorEngine.Generated.NetLaw
import TensorEngine.Proofs.NetLaw.Lemmas

namespace TensorEngine

theorem network_unused_input_column_identity_holds : network_unused_input_column_identity := by
  intro act dact dl η n W U v z
  refine ⟨?_, ?_, Programs.GenX.netOut_replace_second act W U v z⟩
  · intro i
    simp [Programs.GenX.netGradU]
  · intro i
    simp [Programs.GenX.netStepU, Programs.GenX.netGradU]

end TensorEngine
