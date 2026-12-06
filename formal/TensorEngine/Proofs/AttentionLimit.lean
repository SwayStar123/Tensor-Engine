/- Proofs of the generated claim statements of area AttentionLimit (`TensorEngine/Generated/AttentionLimit.lean`, generated
   from `tensor_engine/claims/attention_limit.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/AttentionLimit/`:
   `LinProg` (linear-coefficient NETSOR⊤+ programs: master theorem without rank hypothesis), `Tags` / `Forms` /
   `FormsOrder*` / `FormsPl` (the attention program, its well-orderedness and pseudo-Lipschitz coefficients),
   `Net` / `Grad` (the executed network and its gradient), `Exec1`-`Exec5` (the program is T executed SGD steps),
   `Init` (the sign-flip symmetry), `Limit` (the limits); round 6: `Step2` (the algebra of the limit calculus for the
   second step's scores); round 7 (T14 A): `MCalc` (the limit row map as a calculus on L²(γ), in `Programs/General/X`), `Pos` (instruction positions
   by tag), `RowEval` (limit moments from the row map), `Gram` / `LinForm` / `Recon` (the row map by tag; G-vars as linear forms, Gaussian parts and Ż terms), `Gram2` /
   `Gram3` (the limit Gram table of the step-2 setting for any S, no pivot hypothesis), `Chain` (the moments from the table),
   `Step2Forms`, `Step2G` (the closed form for any S), `Step2Limit` (step 2 for any S as a theorem about `attnMomStar`, S = 2 as
   a corollary), `AdamFirst` (Adam's first update on a zero-limit gradient). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.AttentionLimit
import TensorEngine.Proofs.AttentionLimit.AdamFirst
import TensorEngine.Proofs.AttentionLimit.NetGenEq
import TensorEngine.Proofs.AttentionLimit.Step2Limit

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem attention_t_steps_executed_identity_holds : attention_t_steps_executed_identity := by
  intro S d T x η dl n Ws t
  exact ⟨Programs.AttnNet.inv_all t, fun p q => ⟨Programs.AttnNet.exec_out t p, Programs.AttnNet.exec_score t p q,
    Programs.AttnNet.exec_attn t p q, Programs.AttnNet.bwd_Pm (Programs.AttnNet.inv_allWith t) p q⟩⟩

theorem attention_backward_is_gradient_identity_holds : attention_backward_is_gradient_identity := by
  intro S n ℓ dl hℓ W D H
  exact Programs.AttnNet.net_hasDerivAt_dir ℓ dl hℓ W D H

theorem attention_limit_identity_holds : attention_limit_identity := by
  refine ⟨fun y => Programs.GenX.lip_sub y, ?_⟩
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

theorem attention_step2_closed_form_identity_holds : attention_step2_closed_form_identity := by
  intro η y
  exact ⟨Programs.AttnNet.Step2.score2_closed η y, Programs.AttnNet.Step2.score2_antisymm η y,
    fun q => Programs.AttnNet.Step2.score2_row0 η y q, Programs.AttnNet.Step2.score2_ne_zero η y⟩

theorem attention_step2_limit_general_identity_holds : attention_step2_limit_general_identity :=
  ⟨fun η y => ⟨Programs.AttnNet.Step2L.gramTable_δ η y, Programs.AttnNet.Step2L.attnMomStar_sc1 _ η y,
    Programs.AttnNet.Step2L.attnMomStar_f1_δ η y,
    Programs.AttnNet.Step2L.attnMomStar_dP1_δ η y, Programs.AttnNet.Step2L.attnMomStar_sc2_δ η y,
    Programs.AttnNet.Step2L.attn_exec_score2_limit_δ η y,
    fun p q hη hc hP hg => Programs.AttnNet.Step2L.attnMomStar_sc2_ne_zero η y p q hη hc hP hg⟩,
  fun hS => Programs.AttnNet.Step2L.step2_witness3 hS⟩

theorem attention_step2_tokens_identity_holds : attention_step2_tokens_identity :=
  ⟨fun x η y => ⟨Programs.AttnNet.Gm2.gramTable x η y, Programs.AttnNet.Step2L.attnMomStar_sc1 x η y,
    Programs.AttnNet.Step2L.attnMomStar_f1 x η y, Programs.AttnNet.Step2L.attnMomStar_dP1 x η y,
    Programs.AttnNet.Step2L.attnMomStar_sc2 x η y, Programs.AttnNet.Step2L.attn_exec_score2_limit x η y⟩,
  Programs.AttnNet.Step2L.step2_witness_rep⟩

theorem attention_step2_limit_identity_holds : attention_step2_limit_identity := by
  intro η y
  refine ⟨Programs.AttnNet.Step2L.attnMomStar_sc2_two η y, Programs.AttnNet.Step2L.attnMomStar_f1_two η y,
    Programs.AttnNet.Step2L.attnMomStar_dP1_two η y, Programs.AttnNet.Step2L.attn_exec_score2_limit_two η y,
    fun hη hy hc => ?_, ?_⟩
  · rw [Programs.AttnNet.Step2L.attnMomStar_sc2_two]
    exact Programs.AttnNet.Step2.score2_ne_zero η y hη hy hc
  · rw [Programs.AttnNet.Step2L.attnMomStar_sc2_two]
    exact Programs.AttnNet.Step2.score2_example

theorem attention_step2_general_closed_form_identity_holds :
    attention_step2_general_closed_form_identity := by
  exact ⟨Programs.AttnNet.Step2G.score2_eq, Programs.AttnNet.Step2G.score2_two,
    Programs.AttnNet.Step2G.score2_ne_zero, Programs.AttnNet.Step2G.score2_witness⟩

theorem attention_adam_first_step_identity_holds : attention_adam_first_step_identity := by
  intro b1 b2 hb1 hb2 ε g
  refine ⟨Rules.Actions.adamDir_one_step ε hb1 hb2 g, fun h => Rules.Actions.adamDir_one_sign hb1 hb2 g h,
    fun hε => Rules.Actions.abs_adamDir_one_le hε hb1 hb2 g, ?_, ?_⟩
  · intro n a ha b gs hg
    exact Rules.Actions.row_sign hb1 hb2 a ha b gs hg
  · intro hε n a b gs hg
    exact Rules.Actions.row_small hε hb1 hb2 a b gs hg

theorem attention_filter_limit_identity_holds : attention_filter_limit_identity := by
  intro S d T x upd dl hl t p q
  exact ⟨Programs.AttnNet.attn_exec_out_limitWith hl t p, Programs.AttnNet.attn_exec_score_limitWith hl t p q,
    Programs.AttnNet.attn_exec_dP_limitWith hl t p q⟩

end TensorEngine
