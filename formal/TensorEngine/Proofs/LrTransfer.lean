/- Proofs of the generated claim statements of area LrTransfer (`TensorEngine/Generated/LrTransfer.lean`, generated
   from `tensor_engine/claims/lr_transfer.py`); the work is in `LearningRateTransfer/Instance/`. -/
import TensorEngine.Generated.LrTransfer
import TensorEngine.Proofs.LearningRateTransfer.AdaptiveTrain
import TensorEngine.Proofs.LearningRateTransfer.FiniteWidth
import TensorEngine.Proofs.LearningRateTransfer.Instance.Transfer
import TensorEngine.Proofs.LearningRateTransfer.Instance.TransferOrderOne
import TensorEngine.Proofs.LearningRateTransfer.SPSelector
import TensorEngine.Proofs.LearningRateTransfer.ZeroReadoutRate

namespace TensorEngine

theorem tanh_one_step_lr_transfer_identity_holds : tanh_one_step_lr_transfer_identity :=
  LearningRateTransfer.Instance.tanh_one_step_lr_transfer

theorem tanh_one_step_lr_transfer_order_one_identity_holds : tanh_one_step_lr_transfer_order_one_identity :=
  LearningRateTransfer.Instance.tanh_one_step_lr_transfer_order_one

end TensorEngine
