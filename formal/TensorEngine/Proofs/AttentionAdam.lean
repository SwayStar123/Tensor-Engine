/- Proofs of the generated AttentionAdam claim statements. -/
import TensorEngine.Generated.AttentionAdam
import TensorEngine.Proofs.AttentionAdam.MatrixInvariant
import TensorEngine.Proofs.AttentionAdam.Layout
import TensorEngine.Proofs.AttentionAdam.Run
import TensorEngine.Proofs.AttentionAdam.Bridge

namespace TensorEngine

theorem attention_adam_rank_s_outer_identity_holds : attention_adam_rank_s_outer_identity := by
  intro S t m n c W₀ left right lr scale x y
  exact ⟨fun i => Programs.AttentionAdam.linear_trained c W₀ left right lr scale x i,
    fun j => Programs.AttentionAdam.linearT_trained c W₀ left right lr scale y j⟩

theorem attention_adam_rank_s_outer_regular_identity_holds : attention_adam_rank_s_outer_regular_identity := by
  intro c hb2 hb2' he S t
  exact Programs.AttentionAdam.rankSMap_bounded_lipschitz c hb2 hb2' he S t

theorem attention_adam_matrix_invariant_identity_holds : attention_adam_matrix_invariant_identity := by
  intro S t m n c lr left right W₀
  exact Programs.AttentionAdam.matrixRun_rankS c lr left right W₀

theorem attention_adam_genx_layout_identity_holds : attention_adam_genx_layout_identity := by
  exact Programs.AttentionAdam.layout_valid

theorem attention_adam_run_executed_identity_holds : attention_adam_run_executed_identity := by
  intro c lr eps S n dl H W₀ t
  exact Programs.AttentionAdam.run_matrix_invariant c lr eps dl H W₀ t

theorem attention_adam_t_steps_executed_identity_holds : attention_adam_t_steps_executed_identity := by
  intro c lr eps S n dl H W₀ t
  rcases Programs.AttentionAdam.run_weights_rankS c lr eps dl H W₀ t with ⟨hQ, hK, hV, hO, hv⟩
  refine ⟨hQ, hK, hV, hO, ?_⟩
  funext i j
  simpa [Programs.AttentionAdam.State.weights, Fin.eq_zero j] using congrFun (congrFun hv i) j

theorem attention_adam_outer_consistent_identity_holds : attention_adam_outer_consistent_identity := by
  intro c hb2 hb2' he S t
  exact Programs.AttentionAdam.rankSMap_bounded_lipschitz c hb2 hb2' he S t

end TensorEngine
