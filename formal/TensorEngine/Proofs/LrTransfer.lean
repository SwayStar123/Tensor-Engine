/- Proofs of the generated claim statements of area LrTransfer (`TensorEngine/Generated/LrTransfer.lean`, generated
   from `tensor_engine/claims/lr_transfer.py`) built by the default library (the TwoStepCert library's claim:
   `LrTransferTwoStepCert.lean`); the work is in `LearningRateTransfer/`. -/
import TensorEngine.Generated.LrTransfer
import TensorEngine.Proofs.LearningRateTransfer.Crossing
import TensorEngine.Proofs.LearningRateTransfer.Instance.TransferEveryHorizon
import TensorEngine.Proofs.LearningRateTransfer.Instance.TransferTwoStep
import TensorEngine.Proofs.LearningRateTransfer.RandomLrTrain
import TensorEngine.Proofs.LearningRateTransfer.SPSelector
import TensorEngine.Proofs.LearningRateTransfer.ZeroReadoutRate

namespace TensorEngine

theorem tanh_one_step_lr_transfer_identity_holds : tanh_one_step_lr_transfer_identity :=
  LearningRateTransfer.Instance.tanh_one_step_lr_transfer

theorem tanh_one_step_lr_transfer_order_one_identity_holds : tanh_one_step_lr_transfer_order_one_identity :=
  LearningRateTransfer.Instance.tanh_one_step_lr_transfer_order_one

theorem tanh_lr_transfer_order_one_every_horizon_identity_holds : tanh_lr_transfer_order_one_every_horizon_identity :=
  LearningRateTransfer.Instance.tanh_lr_transfer_order_one_every_horizon

theorem tanh_argmin_set_transfer_identity_holds : tanh_argmin_set_transfer_identity :=
  fun y a b _ _ hab ht => ⟨LearningRateTransfer.tanh_argminSet_nonempty y hab ht,
    (LearningRateTransfer.Instance.exists_measurable_argmin_selector_on y a b hab _ _).imp fun _ h => h.2,
    fun eta harg => LearningRateTransfer.tanh_argmin_set_transfer y a b ht eta harg⟩

theorem tanh_crossing_zero_stability_identity_holds : tanh_crossing_zero_stability_identity :=
  ⟨fun y ξ h a b _ _ hh ha hb ht hsign =>
    ⟨LearningRateTransfer.crossing_zero_stability y ξ h hh ht hsign,
      LearningRateTransfer.crossing_argmin_stability y ξ h a b hh ha hb ht hsign⟩,
    fun _ hy hy' => LearningRateTransfer.Instance.one_step_sign_change hy hy'⟩

theorem tanh_horizon_noncollapse_identity_holds : tanh_horizon_noncollapse_identity :=
  ⟨LearningRateTransfer.Instance.K_bounds.1, LearningRateTransfer.Instance.K_bounds.2, fun y _ _ ht =>
    ⟨rfl, rfl, fun _ hη => LearningRateTransfer.Expansion.limit_taylor_every_horizon y ht hη,
      LearningRateTransfer.Expansion.limit_hasDerivAt_every_horizon y ht, fun _ hy hb h1 =>
        ⟨rfl, LearningRateTransfer.Expansion.horizonRadius_pos hy hb h1,
          LearningRateTransfer.tanh_argminSet_nonempty y hb.le ht,
          LearningRateTransfer.Expansion.horizon_argmin_noncollapse hy hb ht h1,
          fun eta harg => LearningRateTransfer.Expansion.horizon_executed_noncollapse hy hb ht h1 eta harg⟩⟩⟩

theorem tanh_one_step_noncollapse_identity_holds : tanh_one_step_noncollapse_identity :=
  fun y => ⟨LearningRateTransfer.Instance.one_step_limit_taylor y, fun _ hy hb =>
    ⟨rfl, LearningRateTransfer.Instance.nonCollapseRadius_pos hy hb,
      LearningRateTransfer.Instance.one_step_argmin_noncollapse hy hb,
      fun eta harg => LearningRateTransfer.Instance.one_step_executed_noncollapse hy hb eta harg⟩,
    fun _ hy hy' hb hb3 => LearningRateTransfer.Instance.one_step_argmin_near_inverse_K hy hy' hb hb3⟩

theorem sp_tanh_min_argmin_rate_identity_holds : sp_tanh_min_argmin_rate_identity := fun T hT y _ hη n =>
  ⟨LearningRateTransfer.measurable_minArgmin hη.le (LearningRateTransfer.SPTanh.continuous_genxLoss y T n),
    LearningRateTransfer.minArgmin_isArgmin hη.le (LearningRateTransfer.SPTanh.continuous_genxLoss y T n),
    fun Ws _ h => LearningRateTransfer.minArgmin_le hη.le (LearningRateTransfer.SPTanh.continuous_genxLoss y T n) Ws h,
    fun hn _ hδ => LearningRateTransfer.SPTanh.sp_tanh_min_argmin_rate hT y hη hn hδ⟩

theorem sp_tanh_no_uniform_transfer_identity_holds : sp_tanh_no_uniform_transfer_identity :=
  fun _ hT y _ hη => LearningRateTransfer.SPTanh.sp_tanh_no_uniform_transfer hT y hη

end TensorEngine
