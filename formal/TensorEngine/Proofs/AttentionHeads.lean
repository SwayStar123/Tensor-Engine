/- Proofs of the generated claim statements of area AttentionHeads (`TensorEngine/Generated/AttentionHeads.lean`, generated
   from `tensor_engine/claims/attention_heads.py`). One `<claim>_identity_holds` per claim. Lemmas under
   `Proofs/AttentionHeads/` (an adaptation of the round-4 single-head development `Proofs/AttentionLimit/`, whose generic
   linear-coefficient program library `LinProg` / `ExecGen` / `Softmax` is reused unchanged):
   `Tags` / `Forms` (the multi-head program with a trained embedding), `Order` (well-orderedness), `Pl` (pseudo-Lipschitz
   coefficients), `Net` / `Grad` (the executed network and its gradient, embedding included), `Exec1`-`Exec4` (the program
   is T executed SGD steps), `Init` (the sign-flip symmetry), `Limit` (the limits), `OneHot` (one-hot inputs), `FrozenEval` / `Dp0` /
   `FirstStep` (exact symmetry arguments on the frozen program: the first-step gradient at the attention logits and the
   first-step scores vanish in the limit), `Step2H` / `GramH0`-`GramH4` / `Step2Limit` (the second step with distinct
   one-hot tokens and the squared loss, from the limit row map). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.AttentionHeads
import TensorEngine.Proofs.AttentionHeads.FirstStep
import TensorEngine.Proofs.AttentionHeads.Grad
import TensorEngine.Proofs.AttentionHeads.Step2Limit

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem heads_merge_projection_identity_holds : heads_merge_projection_identity := by
  intro H n f WO A i
  exact Programs.Heads.merge_linear f WO A i

theorem heads_t_steps_executed_identity_holds : heads_t_steps_executed_identity := by
  intro H S d T x η dl n Ws t
  exact ⟨Programs.Heads.inv_all t, fun hd p q => ⟨Programs.Heads.exec_out t p, Programs.Heads.exec_score hd t p q,
    Programs.Heads.exec_attn hd t p q, Programs.Heads.exec_dP hd t p q,
    fun r hr => Programs.Heads.exec_gh t r hr q p⟩⟩

theorem heads_backward_is_gradient_identity_holds : heads_backward_is_gradient_identity := by
  intro H S d n ℓ dl hℓ W D x
  exact Programs.Heads.net_hasDerivAt_dir ℓ dl hℓ W D x

theorem heads_limit_identity_holds : heads_limit_identity := by
  refine ⟨fun y => Programs.GenX.lip_sub y, ?_⟩
  intro H S d T x η dl hl
  exact Programs.Heads.heads_limit hl

theorem heads_t_steps_limit_identity_holds : heads_t_steps_limit_identity := by
  intro H S d T x η dl hl t hd p q
  exact ⟨Programs.Heads.heads_exec_out_limit hl t p, Programs.Heads.heads_exec_score_limit hl hd t p q,
    Programs.Heads.heads_exec_weights_limit hl hd t p q, Programs.Heads.heads_exec_dP_limit hl hd t p q,
    fun r hr => Programs.Heads.heads_exec_gram_limit hl t r hr q p⟩

theorem heads_init_uniform_identity_holds : heads_init_uniform_identity := by
  intro H S d T x η dl hl hd p q
  exact ⟨Programs.Heads.hdMomStar_sc_zero hl hd p q, Programs.Heads.heads_init_scores hl hd p q,
    Programs.Heads.heads_init_uniform hl hd p q⟩

theorem heads_first_step_attention_identity_holds : heads_first_step_attention_identity := by
  intro H S d T x η dl hl hd p q
  exact ⟨Programs.Heads.hdMomStar_dp_zero hl hd (Programs.Heads.t0 T) rfl p q,
    Programs.Heads.heads_exec_dP0_zero hl hd p q, Programs.Heads.heads_exec_dS0_zero hl hd p q,
    fun t ht => ⟨Programs.Heads.hdMomStar_sc_one_zero hl hd t ht p q,
      Programs.Heads.heads_exec_scores1_zero hl hd t ht p q,
      Programs.Heads.heads_exec_weights1_uniform hl hd t ht p q⟩⟩

theorem heads_onehot_embedding_identity_holds : heads_onehot_embedding_identity := by
  intro H S d T tok η dl n Ws t
  exact ⟨fun W p i => Programs.Heads.nH_oneHot W tok p i, fun p p' => Programs.Heads.gx_oneHot tok p p',
    fun i c => Programs.Heads.inv_E_oneHot tok rfl (Programs.Heads.inv_all t) i c,
    fun i c hc => Programs.Heads.E_unseen tok rfl (Programs.Heads.inv_all t) i c hc⟩

theorem heads_step2_limit_identity_holds : heads_step2_limit_identity := by
  open Programs.Heads.Hs Programs.AttnNet.Ch in
  refine ⟨fun η y => ⟨hd_sc1 xI η y, fun p => ?_, fun hd p q => ?_, fun p' p => ?_, fun r p => ?_, fun hd p q => ?_,
    fun hd p q => ?_, fun r p => ?_⟩, fun H η => hd_sc2_e0 η H, hd_witness⟩
  · rw [hd_f1, Gx_xI]
  · rw [hd_dP1, Gx_xI]
  · rw [hd_gh10, Gx_xI]
    rfl
  · rw [hd_gh21, Gx_xI]
  · rw [hd_sc2, Gx_xI]
  · simpa only [Gx_xI] using hd_exec_score2 xI η y hd p q
  · simpa only [Gx_xI] using hd_exec_gram21 xI η y r p

theorem heads_step2_tokens_identity_holds : heads_step2_tokens_identity :=
  ⟨fun x η y => ⟨Programs.Heads.Hs.hd_sc1 x η y, Programs.Heads.Hs.hd_f1 x η y, Programs.Heads.Hs.hd_dP1 x η y,
    Programs.Heads.Hs.hd_gh10 x η y, Programs.Heads.Hs.hd_gh21 x η y, Programs.Heads.Hs.hd_sc2 x η y,
    Programs.Heads.Hs.hd_exec_score2 x η y, Programs.Heads.Hs.hd_exec_gram21 x η y⟩,
    Programs.Heads.Hs.hd_witness_rep⟩

theorem heads_filter_limit_identity_holds : heads_filter_limit_identity := by
  refine ⟨?_, fun η β wd => ⟨Programs.LinearFilter.ent_heavyBall η β wd,
    Programs.LinearFilter.mat_heavyBall η β wd⟩⟩
  intro H S d T x upd dl hl t hd p q
  exact ⟨Programs.Heads.heads_exec_out_limitWith hl t p, Programs.Heads.heads_exec_score_limitWith hl hd t p q,
    Programs.Heads.heads_exec_dP_limitWith hl hd t p q⟩

end TensorEngine
