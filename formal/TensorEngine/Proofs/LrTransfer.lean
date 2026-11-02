/- Proofs of the generated claim statements of area LrTransfer (`TensorEngine/Generated/LrTransfer.lean`, generated
   from `tensor_engine/claims/lr_transfer.py`); the work is in `LearningRateTransfer/`. -/
import TensorEngine.Generated.LrTransfer
import TensorEngine.Proofs.LearningRateTransfer.AdaptiveTrain
import TensorEngine.Proofs.LearningRateTransfer.Crossing
import TensorEngine.Proofs.LearningRateTransfer.FiniteWidth
import TensorEngine.Proofs.LearningRateTransfer.Instance.NonCollapse
import TensorEngine.Proofs.LearningRateTransfer.SPSelector
import TensorEngine.Proofs.LearningRateTransfer.ZeroReadoutRate

namespace TensorEngine

theorem tanh_one_step_lr_transfer_identity_holds : tanh_one_step_lr_transfer_identity :=
  LearningRateTransfer.Instance.tanh_one_step_lr_transfer

theorem tanh_argmin_set_transfer_identity_holds : tanh_argmin_set_transfer_identity :=
  fun y a b _ _ ht eta harg => LearningRateTransfer.tanh_argmin_set_transfer y a b ht eta harg

theorem tanh_crossing_zero_stability_identity_holds : tanh_crossing_zero_stability_identity :=
  fun y ξ h a b _ _ hh ha hb ht hsign =>
    ⟨LearningRateTransfer.crossing_zero_stability y ξ h hh ht hsign,
      LearningRateTransfer.crossing_argmin_stability y ξ h a b hh ha hb ht hsign⟩

theorem tanh_one_step_noncollapse_identity_holds : tanh_one_step_noncollapse_identity :=
  fun y => ⟨LearningRateTransfer.Instance.one_step_limit_taylor y,
    LearningRateTransfer.Instance.one_step_limit_hasDerivAt y, fun _ hy hb =>
      ⟨rfl, LearningRateTransfer.Instance.nonCollapseRadius_pos hy hb,
        LearningRateTransfer.Instance.one_step_argmin_noncollapse hy hb,
        fun _ hc eta harg => LearningRateTransfer.Instance.one_step_executed_noncollapse hy hb hc eta harg⟩⟩

end TensorEngine
