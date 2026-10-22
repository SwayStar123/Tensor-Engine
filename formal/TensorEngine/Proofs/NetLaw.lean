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

namespace TensorEngine

open MeasureTheory

theorem network_initial_weights_joint_law_identity_holds : network_initial_weights_joint_law_identity := by
  intro M n w₀ w₁ w₂ h₀₁ h₀₂ h₁₂
  exact Programs.GenX.matsLaw_map_two_columns_blk w₀ w₁ w₂ h₀₁ h₀₂ h₁₂

end TensorEngine

namespace TensorEngine

theorem network_program_initial_columns_identity_holds : network_program_initial_columns_identity := by
  intro act dact dl η T n Ws
  exact ⟨Programs.GenX.tG_zero_eq_gaussianColumn act dact dl η T n Ws,
    Programs.GenX.tG_one_eq_gaussianColumn act dact dl η T n Ws⟩

end TensorEngine

namespace TensorEngine

open MeasureTheory

theorem network_law_event_transport_identity_holds : network_law_event_transport_identity := by
  intro α β _ _ μ ν f hf hmap E hE
  rw [← hmap, Measure.map_apply hf hE]

end TensorEngine

namespace TensorEngine

theorem network_sgd_bad_event_measurable_identity_holds : network_sgd_bad_event_measurable_identity := by
  intro act dact dl ha hd hl η c ε n t
  exact Programs.GenX.measurableSet_sgdRun_bad act dact dl ha hd hl η c ε t

end TensorEngine

namespace TensorEngine

open MeasureTheory

theorem network_initial_weights_with_unused_column_identity_holds :
    network_initial_weights_with_unused_column_identity := by
  intro M n w₀ w₁ w₂ w₃ h₀₁ h₀₂ h₀₃ h₁₂ h₁₃ h₂₃
  exact Programs.GenX.matsLaw_map_three_columns_blk w₀ w₁ w₂ w₃
    h₀₁ h₀₂ h₀₃ h₁₂ h₁₃ h₂₃

end TensorEngine
