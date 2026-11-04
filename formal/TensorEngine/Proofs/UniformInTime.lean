import TensorEngine.Generated.UniformInTime
import TensorEngine.Proofs.UniformInTime.Final
import TensorEngine.Proofs.UniformInTime.Adam.Final

/-! The long-training headlines as the engine's claims. -/

namespace TensorEngine

theorem uniform_in_time_identity_holds : uniform_in_time_identity :=
  UniformInTime.Tanh.uniform_in_time

theorem uniform_in_time_order_one_identity_holds : uniform_in_time_order_one_identity :=
  UniformInTime.Tanh.uniform_in_time_order_one

theorem adam_uniform_in_time_identity_holds : adam_uniform_in_time_identity :=
  fun _ _ _ _ _ _ h1 h2 h3 h4 h5 h6 h7 h8 h9 => UniformInTime.Adam.adam_uniform_in_time h1 h2 h3 h4 h5 h6 h7 h8 h9

theorem feature_learning_identity_holds : feature_learning_identity :=
  UniformInTime.Tanh.feature_learning_first_step

end TensorEngine
