/- Proofs of the generated claim statements of area AttentionLimit (`TensorEngine/Generated/AttentionLimit.lean`, generated
   from `tensor_engine/claims/attention_limit.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/AttentionLimit/`:
   `LinProg` (linear-coefficient NETSOR⊤+ programs: master theorem without rank hypothesis), `Tags` / `Forms` /
   `FormsOrder*` / `FormsPl` (the attention program, its well-orderedness and pseudo-Lipschitz coefficients),
   `Net` / `Grad` (the executed network and its gradient), `Exec1`-`Exec5` (the program is T executed SGD steps),
   `Init` (the sign-flip symmetry), `Limit` (the limits). -/
import TensorEngine.Generated.AttentionLimit
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.AttentionLimit.Limit
import TensorEngine.Proofs.AttentionLimit.Grad

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem attention_t_steps_executed_identity_holds : attention_t_steps_executed_identity := by
  intro S d T x η dl n Ws t
  exact ⟨Programs.AttnNet.inv_all t, fun p q => ⟨Programs.AttnNet.exec_out t p, Programs.AttnNet.exec_score t p q,
    Programs.AttnNet.exec_attn t p q, Programs.AttnNet.bwd_Pm (Programs.AttnNet.inv_all t) p q⟩⟩

theorem attention_backward_is_gradient_identity_holds : attention_backward_is_gradient_identity := by
  intro S n ℓ dl hℓ W D H
  exact Programs.AttnNet.net_hasDerivAt_dir ℓ dl hℓ W D H

theorem attention_limit_identity_holds : attention_limit_identity := by
  refine ⟨fun y => Programs.AttnNet.lip_sub y, ?_⟩
  intro S d T x η dl hl
  exact Programs.AttnNet.attn_limit hl

theorem attention_t_steps_limit_identity_holds : attention_t_steps_limit_identity := by
  intro S d T x η dl hl t p q
  exact ⟨Programs.AttnNet.attn_exec_out_limit hl t p, Programs.AttnNet.attn_exec_score_limit hl t p q,
    Programs.AttnNet.attn_exec_weights_limit hl t p q, Programs.AttnNet.attn_exec_dP_limit hl t p q⟩

theorem attention_init_uniform_identity_holds : attention_init_uniform_identity := by
  intro S d T x η dl hl p q
  exact ⟨Programs.AttnNet.attnMomStar_sc_zero hl p q, Programs.AttnNet.attn_init_scores hl p q,
    Programs.AttnNet.attn_init_uniform hl p q⟩

end TensorEngine
