/- Proofs of the generated claim statements of area AbsInt (`TensorEngine/Generated/AbsInt.lean`, generated from
   `tensor_engine/claims/absint.py`): the composition theorem and the per-kind obligations proved in `AbsInt/Kinds/`. -/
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

end TensorEngine
