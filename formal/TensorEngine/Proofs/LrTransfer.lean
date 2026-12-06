/- Proofs of the generated claim statements of area LrTransfer (`TensorEngine/Generated/LrTransfer.lean`, generated
   from `tensor_engine/claims/lr_transfer.py`) built by the default library (the TwoStepCert library's claim:
   `LrTransferTwoStepCert.lean`); the work is in `LearningRateTransfer/`. -/
import TensorEngine.Generated.LrTransfer
import TensorEngine.Proofs.LearningRateTransfer.Activations
import TensorEngine.Proofs.LearningRateTransfer.Instance.TransferEveryHorizon
import TensorEngine.Proofs.LearningRateTransfer.Instance.TransferTwoStep
import TensorEngine.Proofs.LearningRateTransfer.SPNet.Activations
import TensorEngine.Proofs.LearningRateTransfer.SPSelector
import TensorEngine.Proofs.LearningRateTransfer.ZeroReadoutRate

namespace TensorEngine

theorem tanh_one_step_lr_transfer_identity_holds : tanh_one_step_lr_transfer_identity :=
  LearningRateTransfer.Instance.tanh_one_step_lr_transfer

theorem tanh_one_step_lr_transfer_order_one_identity_holds : tanh_one_step_lr_transfer_order_one_identity :=
  LearningRateTransfer.Instance.tanh_one_step_lr_transfer_order_one

theorem tanh_lr_transfer_order_one_every_horizon_identity_holds : tanh_lr_transfer_order_one_every_horizon_identity :=
  LearningRateTransfer.Instance.tanh_lr_transfer_order_one_every_horizon

theorem lr_limit_transfer_identity_holds : lr_limit_transfer_identity :=
  LearningRateTransfer.lr_limit_transfer

theorem heavy_ball_random_lr_limit_identity_holds : heavy_ball_random_lr_limit_identity := by
  intro act dact dl h hd β wd T t ht ηn η0 hη
  obtain ⟨B, hB⟩ := h.bdd_dact
  exact LearningRateTransfer.heavyBall_random_lr_limit h.lip_act h.lip_dact hB hd β wd ht ηn η0 hη

theorem lr_argmin_set_transfer_identity_holds : lr_argmin_set_transfer_identity :=
  LearningRateTransfer.lr_argmin_set_transfer

theorem lr_transfer_activations_identity_holds : lr_transfer_activations_identity :=
  LearningRateTransfer.lr_transfer_activations

theorem tanh_one_step_sign_change_identity_holds : tanh_one_step_sign_change_identity :=
  fun _ hy hy' => LearningRateTransfer.Instance.one_step_sign_change hy hy'

theorem tanh_horizon_noncollapse_identity_holds : tanh_horizon_noncollapse_identity :=
  ⟨LearningRateTransfer.Instance.K_bounds.1, LearningRateTransfer.Instance.K_bounds.2, fun y _ _ ht =>
    ⟨rfl, rfl, fun _ hη => LearningRateTransfer.Expansion.limit_taylor_every_horizon y ht hη,
      LearningRateTransfer.Expansion.limit_hasDerivAt_every_horizon y ht, fun _ hy hb h1 =>
        ⟨rfl, LearningRateTransfer.Expansion.horizonRadius_pos hy hb h1,
          (LearningRateTransfer.lr_argmin_set_transfer _ _ _ ⟨⟨Programs.GenX.lip_tanh, Programs.GenX.lip_dtanh,
            ⟨1, Programs.GenX.abs_dtanh_le_one⟩⟩, ⟨1, fun x => (Real.abs_tanh_lt_one x).le⟩⟩
            (Programs.GenX.lip_sub y) y 0 _ _ _ hb.le ht).1,
          LearningRateTransfer.Expansion.horizon_argmin_noncollapse hy hb ht h1,
          fun eta harg => LearningRateTransfer.Expansion.horizon_executed_noncollapse hy hb ht h1 eta harg⟩⟩⟩

theorem tanh_one_step_noncollapse_identity_holds : tanh_one_step_noncollapse_identity :=
  fun y => ⟨LearningRateTransfer.Instance.one_step_limit_taylor y, fun _ hy hb =>
    ⟨rfl, LearningRateTransfer.Instance.nonCollapseRadius_pos hy hb,
      LearningRateTransfer.Instance.one_step_argmin_noncollapse hy hb,
      fun eta harg => LearningRateTransfer.Instance.one_step_executed_noncollapse hy hb eta harg⟩,
    fun _ hy hy' hb hb3 => LearningRateTransfer.Instance.one_step_argmin_near_inverse_K hy hy' hb hb3⟩

theorem sp_min_argmin_rate_identity_holds : sp_min_argmin_rate_identity :=
  LearningRateTransfer.SPNet.sp_min_argmin_rate

theorem sp_no_uniform_transfer_identity_holds : sp_no_uniform_transfer_identity :=
  LearningRateTransfer.SPNet.sp_no_uniform_transfer

theorem sp_activations_identity_holds : sp_activations_identity :=
  LearningRateTransfer.SPNet.sp_activations

end TensorEngine
