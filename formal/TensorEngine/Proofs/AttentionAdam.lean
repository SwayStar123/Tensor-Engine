/- Proofs of the generated AttentionAdam claim statements. -/
import TensorEngine.Generated.AttentionAdam
import TensorEngine.Proofs.AttentionAdam.OutOne

namespace TensorEngine

theorem attention_adam_rank_s_outer_identity_holds : attention_adam_rank_s_outer_identity := by
  intro S t m n c W₀ left right lr scale x y _ _ _ _ _
  exact ⟨fun i => Programs.AttentionAdam.linear_trained c W₀ left right lr scale x i,
    fun j => Programs.AttentionAdam.linearT_trained c W₀ left right lr scale y j⟩

theorem attention_adam_rank_s_outer_regular_identity_holds : attention_adam_rank_s_outer_regular_identity := by
  intro c hb2 hb2' he S t
  exact Programs.AttentionAdam.rankSMap_bounded_lipschitz c hb2 hb2' he S t

theorem attention_adam_matrix_invariant_identity_holds : attention_adam_matrix_invariant_identity := by
  intro S t m n c lr left right W₀ _ _ _ _ _
  exact Programs.AttentionAdam.matrixRun_rankS c lr left right W₀

theorem attention_adam_run_executed_identity_holds : attention_adam_run_executed_identity := by
  intro c lr eps S n dl H W₀ t _ _ _ _ _
  exact Programs.AttentionAdam.run_matrix_invariant c lr eps dl H W₀ t

theorem attention_adam_weights_rank_s_identity_holds : attention_adam_weights_rank_s_identity := by
  intro c lr eps S n dl H W₀ t _ _ _ _ _
  rcases Programs.AttentionAdam.run_weights_rankS c lr eps dl H W₀ t with ⟨hQ, hK, hV, hO, hv⟩
  refine ⟨hQ, hK, hV, hO, ?_⟩
  funext i j
  simpa [Programs.AttentionAdam.State.weights, Fin.eq_zero j] using congrFun (congrFun hv i) j

theorem attention_adam_t_steps_executed_identity_holds : attention_adam_t_steps_executed_identity := by
  intro S d c T n Ws
  exact Programs.AttentionAdam.Prog.t_steps_executed c T Ws

theorem attention_adam_outer_consistent_identity_holds : attention_adam_outer_consistent_identity := by
  intro S d c T hc
  exact ⟨Programs.AttentionAdam.Prog.outerPL_star T hc, Programs.AttentionAdam.Prog.consistent_star c T⟩

theorem attention_adam_limit_identity_holds : attention_adam_limit_identity := by
  intro S d c T hc t ht
  exact Programs.AttentionAdam.Prog.limits hc t ht

theorem attention_adam_avg_limit_identity_holds : attention_adam_avg_limit_identity := by
  intro S d c T hc D sel hsel f L hf
  exact Programs.AttentionAdam.Prog.net_avg_limit hc sel hsel hf

theorem attention_adam_step1_output_sign_identity_holds : attention_adam_step1_output_sign_identity :=
  ⟨Programs.AttentionAdam.Prog.out10_witness,
    fun _ _ hc hx hβ0 hβ1 hT h => Programs.AttentionAdam.Prog.out10_sign hc hx hβ0 hβ1 hT h⟩

theorem attention_adam_step1_pivot_vanishes_identity_holds : attention_adam_step1_pivot_vanishes_identity := by
  intro S d c T hS hc
  exact Programs.AttentionAdam.Prog.step1_pivot_vanishes hc hS

theorem entry_attention_fld_avg_limit_identity_holds : entry_attention_fld_avg_limit_identity := by
  intro S d c p
  letI : Programs.AdamMlp.Plan c.adam := p
  intro T hc D sel hsel f L hf
  exact Programs.AttentionAdam.Prog.fld_avg_limit hc sel hsel hf

end TensorEngine
