import TensorEngine.Generated.UniformInTime
import TensorEngine.Proofs.UniformInTime.Final
import TensorEngine.Proofs.UniformInTime.Uniform

/-! The long-training headlines as the engine's claims. -/

namespace TensorEngine

theorem uniform_in_time_identity_holds : uniform_in_time_identity :=
  UniformInTime.Tanh.uniform_in_time

theorem uniform_in_time_order_one_identity_holds : uniform_in_time_order_one_identity :=
  UniformInTime.Tanh.uniform_in_time_order_one

theorem feature_learning_small_target_identity_holds : feature_learning_small_target_identity :=
  UniformInTime.Tanh.feature_learning_small_target

theorem feature_learning_order_one_identity_holds : feature_learning_order_one_identity :=
  UniformInTime.Tanh.feature_learning_order_one

end TensorEngine
