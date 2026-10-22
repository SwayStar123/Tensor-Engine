/- Proofs of the generated AttentionAdam claim statements. -/
import TensorEngine.Generated.AttentionAdam
import TensorEngine.Proofs.AttentionAdam.MatrixInvariant
import TensorEngine.Proofs.AttentionAdam.Layout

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

end TensorEngine
