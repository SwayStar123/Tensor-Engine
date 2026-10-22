import TensorEngine.Generated.LoraOnset

namespace TensorEngine

 theorem lora_structural_onset_identity_holds : lora_structural_onset_identity := by
  intro n r o A B x g hB
  subst B
  dsimp
  constructor
  · funext k j
    simp
  · rfl

 theorem lora_two_step_orders_identity_holds : lora_two_step_orders_identity := by
  intro s a b c1 c2 hc1 hc2
  constructor
  · ring
  constructor
  · ring
  constructor
  · positivity
  · positivity

end TensorEngine
