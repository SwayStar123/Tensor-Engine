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

theorem network_unused_input_column_run_identity_holds : network_unused_input_column_run_identity := by
  intro act dact dl η n W U v z t
  have h := Programs.GenX.sgdRun_replace_second act dact dl η W U v z t
  refine ⟨h.1, h.2, ?_⟩
  exact Programs.GenX.sgdRun_out_replace_second act dact dl η W U v z t

end TensorEngine
