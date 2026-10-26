/- Proofs of the generated AttentionAdam claim statements. -/
import TensorEngine.Generated.AttentionAdam
import TensorEngine.Proofs.AttentionAdam.Limit
import TensorEngine.Proofs.AttentionAdam.PivotVanish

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

theorem attention_adam_init_limit_identity_holds : attention_adam_init_limit_identity := by
  intro S d c hc hx
  exact Programs.AttentionAdam.Prog.limits_init hc hx

theorem attention_adam_init_pivots_identity_holds : attention_adam_init_pivots_identity := by
  intro S d c T hc hx
  exact ⟨Programs.AttentionAdam.Prog.pivot_fo_init T hc hx, fun hT => Programs.AttentionAdam.Prog.pivot_bo0 T hc hT⟩

theorem attention_adam_one_position_limit_identity_holds : attention_adam_one_position_limit_identity := by
  exact ⟨Programs.AttentionAdam.Prog.one_position_witness, fun c hc hx hη hβ0 hβ1 T hdl t ht =>
    Programs.AttentionAdam.Prog.limits_one_position hc hx hη hβ0 hβ1 T hdl t ht⟩

theorem attention_adam_step1_pivots_fail_identity_holds : attention_adam_step1_pivots_fail_identity := by
  intro S d c T hc hS hT
  exact Programs.AttentionAdam.Prog.step1_pivots_fail hc hS hT

end TensorEngine
