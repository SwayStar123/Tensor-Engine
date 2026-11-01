/- Proofs of the generated claim statements of area LrTransfer (`TensorEngine/Generated/LrTransfer.lean`, generated
   from `tensor_engine/claims/lr_transfer.py`); the work is in `LearningRateTransfer/Instance/`. -/
import TensorEngine.Generated.LrTransfer
import TensorEngine.Proofs.LearningRateTransfer.Instance.Transfer

namespace TensorEngine

theorem tanh_one_step_lr_transfer_identity_holds : tanh_one_step_lr_transfer_identity :=
  LearningRateTransfer.Instance.tanh_one_step_lr_transfer

end TensorEngine
