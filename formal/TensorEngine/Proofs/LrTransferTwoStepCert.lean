/- Proof of the generated claim statement of area LrTransfer that the TwoStepCert library builds
   (`TensorEngine/Generated/LrTransfer.lean`; the default library's proofs are in `LrTransfer.lean`). -/
import TensorEngine.Generated.LrTransfer
import TensorEngine.Proofs.LearningRateTransfer.Instance.TransferTwoStep
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Check.Final

namespace TensorEngine

theorem tanh_two_step_order_one_displacement_identity_holds : tanh_two_step_order_one_displacement_identity :=
  LearningRateTransfer.Instance.tanh_two_step_order_one_displacement_of_bounds
    LearningRateTransfer.Instance.TwoStep.Check.two_step_bounds

end TensorEngine
