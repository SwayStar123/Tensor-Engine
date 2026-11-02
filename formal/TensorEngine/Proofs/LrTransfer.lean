/- Proofs of the generated claim statements of area LrTransfer (`TensorEngine/Generated/LrTransfer.lean`, generated
   from `tensor_engine/claims/lr_transfer.py`); the work is in `LearningRateTransfer/Instance/` and
   `LearningRateTransfer/SPTanh/`. -/
import TensorEngine.Generated.LrTransfer
import TensorEngine.Proofs.LearningRateTransfer.AdaptiveTrain
import TensorEngine.Proofs.LearningRateTransfer.FiniteWidth
import TensorEngine.Proofs.LearningRateTransfer.Instance.Transfer
import TensorEngine.Proofs.LearningRateTransfer.SPSelector
import TensorEngine.Proofs.LearningRateTransfer.SPTanh.Rate
import TensorEngine.Proofs.LearningRateTransfer.ZeroReadoutRate

namespace TensorEngine

theorem tanh_one_step_lr_transfer_identity_holds : tanh_one_step_lr_transfer_identity :=
  LearningRateTransfer.Instance.tanh_one_step_lr_transfer

theorem sp_tanh_min_argmin_rate_identity_holds : sp_tanh_min_argmin_rate_identity :=
  fun _ hT y _ hη _ hn _ hδ => LearningRateTransfer.SPTanh.sp_tanh_min_argmin_rate hT y hη hn hδ

theorem sp_tanh_no_uniform_transfer_identity_holds : sp_tanh_no_uniform_transfer_identity :=
  fun _ hT y _ hη => LearningRateTransfer.SPTanh.sp_tanh_no_uniform_transfer hT y hη

end TensorEngine
