/- Proofs of the generated claim statements of area AbsInt (`TensorEngine/Generated/AbsInt.lean`, generated from
   `tensor_engine/claims/absint.py`): the composition theorem and the per-kind obligations proved in `AbsInt/Kinds/`. -/
import TensorEngine.Generated.AbsInt
import TensorEngine.AbsInt.Kinds.Add
import TensorEngine.AbsInt.Kinds.Linear
import TensorEngine.AbsInt.Kinds.Shape

namespace TensorEngine

theorem absint_of_kinds_identity_holds : absint_of_kinds_identity :=
  fun hr μ X nodes env final h henv hcomp hkind => AbsInt.absint_of_kinds hr μ X nodes env final h henv hcomp hkind

theorem obl_add_dominant_identity_holds : obl_add_dominant_identity :=
  fun _ _ => AbsInt.add_kindSound

theorem obl_depth_stack_identity_identity_holds : obl_depth_stack_identity_identity :=
  fun _ _ => AbsInt.identity_kindSound "depth_stack" (by simp [AbsInt.Pre.identityKinds])

theorem obl_scale_constant_identity_holds : obl_scale_constant_identity :=
  fun _ _ kf cHi cLo N0 => AbsInt.scale_kindSound kf cHi cLo N0

theorem obl_linear_fresh_gaussian_identity_holds : obl_linear_fresh_gaussian_identity :=
  fun _ _ C => AbsInt.linear_init_kindSound C

theorem obl_reshape_bijection_identity_holds : obl_reshape_bijection_identity :=
  fun _ _ => AbsInt.reshape_kindSound

theorem obl_stop_gradient_identity_identity_holds : obl_stop_gradient_identity_identity :=
  fun _ _ => AbsInt.identity_kindSound "stop_gradient" (by simp [AbsInt.Pre.identityKinds])

theorem obl_stream_identity_identity_holds : obl_stream_identity_identity :=
  fun _ _ => AbsInt.identity_kindSound "stream" (by simp [AbsInt.Pre.identityKinds])

end TensorEngine
