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
  fun y a b _ _ hab ht => ⟨LearningRateTransfer.tanh_argminSet_nonempty y hab ht,
    LearningRateTransfer.tanh_executed_argmin_exists y hab _ _,
    fun eta harg => LearningRateTransfer.tanh_argmin_set_transfer y a b ht eta harg⟩

theorem tanh_crossing_zero_stability_identity_holds : tanh_crossing_zero_stability_identity :=
  ⟨fun y ξ h a b _ _ hh ha hb ht hsign =>
    ⟨LearningRateTransfer.crossing_zero_stability y ξ h hh ht hsign,
      LearningRateTransfer.crossing_argmin_stability y ξ h a b hh ha hb ht hsign⟩,
    fun _ hy hy' => LearningRateTransfer.Instance.one_step_sign_change hy hy'⟩

theorem tanh_one_step_noncollapse_identity_holds : tanh_one_step_noncollapse_identity :=
  ⟨LearningRateTransfer.Instance.K_bounds.1, LearningRateTransfer.Instance.K_bounds.2, fun y =>
    ⟨LearningRateTransfer.Instance.one_step_limit_taylor y,
      LearningRateTransfer.Instance.one_step_limit_hasDerivAt y, fun b hy hb =>
        ⟨rfl, LearningRateTransfer.Instance.nonCollapseRadius_pos hy hb,
          LearningRateTransfer.tanh_argminSet_nonempty y hb.le le_rfl,
          LearningRateTransfer.Instance.one_step_argmin_noncollapse hy hb,
          fun eta harg => LearningRateTransfer.Instance.one_step_executed_noncollapse hy hb eta harg⟩⟩⟩

end TensorEngine
