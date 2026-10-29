/- Proofs of the generated AttentionAdam claim statements. -/
import TensorEngine.Generated.AttentionAdam
import TensorEngine.Proofs.AttentionAdam.Corner
import TensorEngine.Proofs.AttentionAdam.Limit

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

theorem attention_adam_init_pivots_identity_holds : attention_adam_init_pivots_identity := by
  intro S d c T hc hx
  exact ⟨fun μ => Programs.AttentionAdam.Prog.pivot_fw T hc hx μ, Programs.AttentionAdam.Prog.pivot_fo_init T hc hx,
    fun hT => Programs.AttentionAdam.Prog.pivot_bo0 T hc hT⟩

theorem attention_adam_limit_identity_holds : attention_adam_limit_identity := by
  intro S d c T hc hx hW t ht
  exact Programs.AttentionAdam.Prog.limits hc hx hW t ht

theorem attention_adam_pos0_limit_identity_holds : attention_adam_pos0_limit_identity := by
  exact ⟨Programs.AttentionAdam.Prog.pos0_witness, fun c T h0 hc hx hη hβ0 hβ1 hdl t ht =>
    Programs.AttentionAdam.Prog.limits_pos0 h0 hc hx hη hβ0 hβ1 hdl t ht⟩

theorem attention_adam_step1_limit_identity_holds : attention_adam_step1_limit_identity := by
  exact ⟨Programs.AttentionAdam.Prog.step1_witness, fun c hc hx hη hβ0 hβ1 hk t ht =>
    Programs.AttentionAdam.Prog.limits_step1 hc hx hη hβ0 hβ1 hk t ht⟩

theorem attention_adam_step2_pivots_identity_holds : attention_adam_step2_pivots_identity :=
  ⟨fun _ _ _ _ hc hη hβ0 hβ1 hdl hlast hK hfo => Programs.AttentionAdam.Prog.pivot_bo_succ hc hη hβ0 hβ1 hdl hlast hK hfo,
    fun _ _ _ hc hη hK hbo hrel => Programs.AttentionAdam.Prog.pivot_fo hc hη hK
      (fun r h1 h2 => (show r = 1 by omega) ▸ hbo) hrel⟩

theorem attention_adam_step2_limit_identity_holds : attention_adam_step2_limit_identity :=
  ⟨Programs.AttentionAdam.Prog.step2_witness, fun _ hc hx hη hβ0 hβ1 hk hrel t ht =>
    Programs.AttentionAdam.Prog.limits_step2 hc hx hη hβ0 hβ1 hk hrel t ht⟩

theorem attention_adam_step2_relation_identity_holds : attention_adam_step2_relation_identity :=
  ⟨fun _ _ _ _ hc h => Programs.AttentionAdam.Prog.structRel_of_perp hc h,
    fun _ _ _ hc hb0 hb1 hβk hk1 h => Programs.AttentionAdam.Prog.perpRel_of_structRel_two hc hb0 hb1 hβk hk1 h,
    fun _ _ _ γ hc hβ h01 hk hγ0 hw => Programs.AttentionAdam.Prog.structRel_corner hc hβ h01 hk γ hγ0 hw,
    Programs.AttentionAdam.Prog.corner_witness⟩

theorem attention_adam_step1_output_sign_identity_holds : attention_adam_step1_output_sign_identity :=
  fun _ _ hc hx hβ0 hβ1 hT h => Programs.AttentionAdam.Prog.out10_sign hc hx hβ0 hβ1 hT h

theorem attention_adam_step2_witness_identity_holds : attention_adam_step2_witness_identity :=
  ⟨Programs.AttentionAdam.Prog.wit2_step2_hyps, fun t ht => Programs.AttentionAdam.Prog.limits_step2_wit2 t ht⟩

theorem attention_adam_step1_pivot_vanishes_identity_holds : attention_adam_step1_pivot_vanishes_identity := by
  intro S d c T hS hc
  exact Programs.AttentionAdam.Prog.step1_pivot_vanishes hc hS

end TensorEngine
