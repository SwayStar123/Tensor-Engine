/- Proofs of the generated claim statements of area AbsInt (`TensorEngine/Generated/AbsInt.lean`, generated from
   `tensor_engine/claims/absint.py`): the composition theorem and the per-kind obligations proved in `AbsInt/Kinds/`. -/
import TensorEngine.AbsInt.Kinds.ActMore
import TensorEngine.AbsInt.Kinds.AddMore
import TensorEngine.AbsInt.Kinds.Mix
import TensorEngine.AbsInt.Kinds.MixWitness
import TensorEngine.AbsInt.Kinds.Product
import TensorEngine.AbsInt.Kinds.Sinkhorn
import TensorEngine.AbsInt.Kinds.Softmax
import TensorEngine.AbsInt.Kinds.StepProduct
import TensorEngine.AbsInt.Kinds.StepProductWitness
import TensorEngine.AbsInt.Kinds.StepShapeMore
import TensorEngine.AbsInt.Kinds.StepShapeMoreWitness
import TensorEngine.Generated.AbsInt

namespace TensorEngine

theorem absint_of_kinds_identity_holds : absint_of_kinds_identity :=
  fun hr μ X nodes env final h henv hcomp hkind => AbsInt.absint_of_kinds hr μ X nodes env final h henv hcomp hkind

theorem absint_deps_run_identity_holds : absint_deps_run_identity :=
  fun h => AbsInt.absint_deps_run h

theorem absint_witness_identity_holds : absint_witness_identity :=
  AbsInt.absint_witness

theorem absint_step_of_kinds_identity_holds : absint_step_of_kinds_identity :=
  fun hr d μ U hU X0 X hX nodes env final h henv hcomp0 hcomp hkind =>
    AbsInt.absint_step_of_kinds hr d μ U hU X0 X hX nodes env final h henv hcomp0 hcomp hkind

theorem absint_step_sweep_identity_holds : absint_step_sweep_identity :=
  fun d nodes env final h hknown S => AbsInt.absint_step_sweep d nodes env final h hknown S

theorem obl_act_exec_identity_holds : obl_act_exec_identity :=
  fun _ _ _ w => AbsInt.act_kindSound w

theorem obl_add_dominant_identity_holds : obl_add_dominant_identity :=
  fun _ _ => AbsInt.add_kindSound

theorem obl_identity_exec_identity_holds : obl_identity_exec_identity :=
  fun _ _ => ⟨AbsInt.identity_kindSound "depth_stack" ⟨_, rfl, rfl⟩,
    AbsInt.identity_kindSound "stop_gradient" ⟨_, rfl, rfl⟩, AbsInt.identity_kindSound "stream" ⟨_, rfl, rfl⟩⟩

theorem obl_scale_constant_identity_holds : obl_scale_constant_identity :=
  fun _ _ kf cHi cLo N0 => AbsInt.scale_kindSound kf cHi cLo N0

theorem obl_linear_fresh_gaussian_identity_holds : obl_linear_fresh_gaussian_identity :=
  fun _ _ C gauss => AbsInt.linear_init_kindSound C gauss

theorem obl_grouped_fresh_gaussian_identity_holds : obl_grouped_fresh_gaussian_identity :=
  fun _ _ C gauss => AbsInt.grouped_init_kindSound C gauss

theorem obl_identity_step_identity_holds : obl_identity_step_identity :=
  fun _ _ => AbsInt.identity_stepKindSound "stop_gradient" ⟨_, rfl, rfl⟩ ⟨_, rfl, rfl⟩

theorem obl_linear_step_outer_identity_holds : obl_linear_step_outer_identity :=
  fun _ _ C CΔ two => AbsInt.linear_step_aligned_kindSound C CΔ two

theorem absint_step_witness_hidden_identity_holds : absint_step_witness_hidden_identity :=
  AbsInt.absint_step_witness_hidden

theorem absint_step_witness_chain_identity_holds : absint_step_witness_chain_identity :=
  AbsInt.absint_step_witness_chain

theorem absint_step_witness_aligned_identity_holds : absint_step_witness_aligned_identity :=
  AbsInt.absint_step_witness_aligned

theorem obl_linear_step_unchanged_input_identity_holds : obl_linear_step_unchanged_input_identity :=
  fun _ _ C CΔ two => AbsInt.linear_step_kindSound C CΔ two

theorem absint_step_witness_identity_holds : absint_step_witness_identity :=
  fun asm => let ⟨h, hc, hs⟩ := AbsInt.absint_step_witness asm; ⟨h, hc, AbsInt.stepOut_twoSided, hs⟩

theorem obl_reshape_step_identity_holds : obl_reshape_step_identity :=
  fun _ _ => AbsInt.reshape_stepKindSound

theorem obl_scale_step_identity_holds : obl_scale_step_identity :=
  fun _ _ kf cHi cLo N0 => AbsInt.scale_stepKindSound kf cHi cLo N0

theorem obl_reshape_bijection_identity_holds : obl_reshape_bijection_identity :=
  fun _ _ => AbsInt.reshape_kindSound

theorem obl_position_reduce_orthogonal_identity_holds : obl_position_reduce_orthogonal_identity :=
  fun _ _ C => AbsInt.positionReduce_kindSound C

theorem absint_reduce_witness_identity_holds : absint_reduce_witness_identity :=
  AbsInt.absint_reduce_witness

theorem absint_witness_mlp2_identity_holds : absint_witness_mlp2_identity :=
  AbsInt.absint_witness_mlp2

theorem absint_witness_catnorm_identity_holds : absint_witness_catnorm_identity :=
  AbsInt.absint_witness_catnorm

theorem absint_witness_attn_prefix_identity_holds : absint_witness_attn_prefix_identity :=
  AbsInt.absint_witness_attn_prefix

theorem absint_witness_parallel_identity_holds : absint_witness_parallel_identity :=
  AbsInt.absint_witness_parallel

theorem obl_act_offset_identity_holds : obl_act_offset_identity :=
  fun _ _ _ w => AbsInt.actOffset_kindSound w

theorem obl_add_orthogonal_identity_holds : obl_add_orthogonal_identity :=
  fun _ _ => AbsInt.add_orth_kindSound

theorem obl_offset_centered_identity_holds : obl_offset_centered_identity :=
  fun _ _ c cLo cHi N0 => AbsInt.offset_kindSound c cLo cHi N0

theorem obl_bias_random_init_identity_holds : obl_bias_random_init_identity :=
  fun _ _ C => ⟨AbsInt.biasAdd_kindSound (Or.inl rfl) C, AbsInt.biasAdd_kindSound (Or.inr rfl) C⟩

theorem obl_lerp_orthogonal_identity_holds : obl_lerp_orthogonal_identity :=
  fun _ _ C => AbsInt.lerp_kindSound C

theorem obl_lerp_deterministic_identity_holds : obl_lerp_deterministic_identity :=
  fun _ _ w sHi N0 => AbsInt.lerpDet_kindSound w sHi N0

theorem obl_concat_parts_identity_holds : obl_concat_parts_identity :=
  fun _ _ ps tot ct Ct N0 => AbsInt.concat_kindSound ps tot ct Ct N0

theorem obl_depth_push_append_identity_holds : obl_depth_push_append_identity :=
  fun _ _ L N0 => AbsInt.depthPush_kindSound L N0

theorem obl_gain_bounded_identity_holds : obl_gain_bounded_identity :=
  fun _ _ w cHi cLo N0 => AbsInt.gain_kindSound w cHi cLo N0

theorem obl_grouped_batched_identity_holds : obl_grouped_batched_identity :=
  fun _ _ C => AbsInt.grouped_batched_kindSound C

theorem obl_shortconv_random_taps_identity_holds : obl_shortconv_random_taps_identity :=
  fun _ _ C => AbsInt.shortconv_kindSound C

theorem obl_norm_eps_dominated_identity_holds : obl_norm_eps_dominated_identity :=
  fun _ _ C l2 => AbsInt.norm_kindSound C l2

theorem obl_attend_coherent_identity_holds : obl_attend_coherent_identity :=
  fun _ _ CK Cw => AbsInt.attend_kindSound CK Cw

theorem obl_depth_read_convex_identity_holds : obl_depth_read_convex_identity :=
  fun _ _ load => AbsInt.depthRead_kindSound load

theorem obl_pool_fixed_any_identity_holds : obl_pool_fixed_any_identity :=
  fun _ _ load => AbsInt.pool_kindSound load

theorem obl_softmax_fixed_keys_identity_holds : obl_softmax_fixed_keys_identity :=
  fun _ _ cK CK => AbsInt.softmax_kindSound cK CK

theorem obl_sinkhorn_fixed_size_identity_holds : obl_sinkhorn_fixed_size_identity :=
  fun _ _ n iters eps => AbsInt.sinkhorn_kindSound n iters eps

theorem obl_expand_copies_identity_holds : obl_expand_copies_identity :=
  fun _ _ => AbsInt.expand_kindSound

theorem obl_rope_rotation_identity_holds : obl_rope_rotation_identity :=
  fun _ _ => AbsInt.rope_kindSound

theorem obl_keymask_visible_identity_holds : obl_keymask_visible_identity :=
  fun _ _ a => AbsInt.keymask_kindSound a

theorem obl_zero_exact_identity_holds : obl_zero_exact_identity :=
  fun _ _ => AbsInt.zero_kindSound

theorem obl_linear_zero_init_identity_holds : obl_linear_zero_init_identity :=
  fun _ _ => AbsInt.linearZero_kindSound

theorem obl_bias_zero_init_identity_holds : obl_bias_zero_init_identity :=
  fun _ _ => ⟨AbsInt.biasZero_kindSound "bias" (Or.inl rfl), AbsInt.biasZero_kindSound "score_bias" (Or.inr rfl)⟩

theorem obl_spatial_transform_fixed_identity_holds : obl_spatial_transform_fixed_identity :=
  fun _ _ πlo πhi c => AbsInt.spatial_kindSound πlo πhi c

theorem obl_mul_fourth_moment_identity_holds : obl_mul_fourth_moment_identity :=
  fun _ _ => AbsInt.mul_kindSound

theorem obl_contract_self_diagonal_identity_holds : obl_contract_self_diagonal_identity :=
  fun _ _ C => AbsInt.contract_kindSound C

theorem obl_expand_step_identity_holds : obl_expand_step_identity :=
  fun _ _ => AbsInt.expand_stepKindSound

theorem obl_keymask_step_identity_holds : obl_keymask_step_identity :=
  fun _ _ a => AbsInt.keymask_stepKindSound a

theorem obl_rope_step_identity_holds : obl_rope_step_identity :=
  fun _ _ => AbsInt.rope_stepKindSound

theorem obl_spatial_transform_step_identity_holds : obl_spatial_transform_step_identity :=
  fun _ _ πlo πhi c => AbsInt.spatial_stepKindSound πlo πhi c

theorem obl_zero_step_identity_holds : obl_zero_step_identity :=
  fun _ _ => AbsInt.zero_stepKindSound

theorem obl_concat_step_identity_holds : obl_concat_step_identity :=
  fun _ _ ps tot ct Ct N0 => AbsInt.concat_stepKindSound ps tot ct Ct N0

theorem obl_gain_step_identity_holds : obl_gain_step_identity :=
  fun _ _ w cHi cLo N0 => AbsInt.gain_step_kindSound w cHi cLo N0

theorem obl_lerp_step_identity_holds : obl_lerp_step_identity :=
  fun _ _ C Cw N0 => AbsInt.lerp_step_kindSound C Cw N0

theorem obl_lerp_det_step_identity_holds : obl_lerp_det_step_identity :=
  fun _ _ w sHi N0 => AbsInt.lerpDet_step_kindSound w sHi N0

theorem obl_shortconv_step_identity_holds : obl_shortconv_step_identity :=
  fun _ _ C Cw N0 => AbsInt.shortconv_step_kindSound C Cw N0

end TensorEngine
