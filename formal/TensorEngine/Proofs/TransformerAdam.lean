/- Proofs of the generated TransformerAdam claim statements. -/
import TensorEngine.Generated.TransformerAdam
import TensorEngine.Proofs.Transformer.FeatureLearning
import TensorEngine.Proofs.Transformer.Gradient
import TensorEngine.Proofs.Transformer.QKLaw

namespace TensorEngine

theorem transformer_adam_executed_identity_holds : transformer_adam_executed_identity := by
  intro c T t n Ws
  exact Programs.Transformer.transformer_adam_executed c t Ws

theorem transformer_own_executed_identity_holds : transformer_own_executed_identity := by
  intro c T t n Ws
  exact Programs.Transformer.transformer_own_executed c t Ws

theorem transformer_adam_gradient_identity_holds : transformer_adam_gradient_identity := by
  intro c K hε hlip hact hloss n hn W w dW dw
  exact Programs.Transformer.transformer_adam_gradient hε hlip hact hloss hn W dW w dw

theorem transformer_adam_spec_identity_holds : transformer_adam_spec_identity := by
  intro c
  exact ⟨Programs.Transformer.tfF_netWf, fun hc => Programs.Transformer.tfF_netReg hc,
    fun n k => Programs.Transformer.tfF_mlr_gauge n k, fun n k => Programs.Transformer.tfF_meps_gauge n k,
    fun n v => Programs.Transformer.tfF_vlr_gauge n v, fun n v => Programs.Transformer.tfF_veps_gauge n v⟩

theorem transformer_adam_limit_program_identity_holds : transformer_adam_limit_program_identity := by
  intro c hc T
  exact Programs.Transformer.transformer_adam_limit_program hc T

theorem transformer_adam_limit_identity_holds : transformer_adam_limit_identity :=
  Programs.Transformer.transformer_adam_limit

theorem transformer_adam_qk_step1_identity_holds : transformer_adam_qk_step1_identity := by
  intro c hc T hT l h
  exact Programs.Transformer.transformer_adam_qk_step1 hc hT l h

theorem transformer_adam_witness_reg_identity_holds : transformer_adam_witness_reg_identity := by
  intro c hw
  exact Programs.Transformer.Witness.reg hw

theorem transformer_adam_witness_gram_pos_identity_holds : transformer_adam_witness_gram_pos_identity := by
  intro c hw T
  exact Programs.Transformer.witness_gramPos hw T

theorem transformer_adam_feature_learning_identity_holds : transformer_adam_feature_learning_identity :=
  Programs.Transformer.transformer_adam_feature_learning

theorem transformer_adam_qk_step1_law_identity_holds : transformer_adam_qk_step1_law_identity :=
  Programs.Transformer.transformer_adam_qk_step1_law

end TensorEngine
