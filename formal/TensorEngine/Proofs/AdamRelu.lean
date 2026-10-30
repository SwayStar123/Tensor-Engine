/- Proofs of the generated claim statements of area AdamRelu (`TensorEngine/Generated/AdamRelu.lean`, generated
   from `tensor_engine/claims/adam_relu.py`). One `<claim>_identity_holds` per claim. The limit is the act-generic
   one of `Proofs/Programs/Adam/` with act' = step(var 0); lemmas under `Proofs/AdamRelu/` (no-atom proofs: `Cfg`,
   `Ideal0`, `PivPos`, `PivRelu`, `NullRelu`, `Final`; round 5, momentum: `NullMom`, `Momentum`, on the frozen-history
   null sets and the trajectory of `Programs/Adam/{FrzNull,Traj}`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.AdamRelu
import TensorEngine.Proofs.AdamRelu.Momentum

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem adam_relu_outer_pair_identity_holds : adam_relu_outer_pair_identity :=
  fun _ _ _ _ _ _ hdl hβ₂ hβ₂' hε => Programs.AdamRelu.relu_pair hdl hβ₂ hβ₂' hε _

theorem adam_relu_null_h2_identity_holds : adam_relu_null_h2_identity :=
  fun _ _ _ _ _ T hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε _ ht =>
    Programs.AdamRelu.relu_null_h2 hdl T hne hη hβ0 hβ1 hβ₂ hβ₂' hε ht

theorem adam_relu_t_steps_limit_identity_holds : adam_relu_t_steps_limit_identity :=
  fun _ _ _ _ _ T hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε hN1 =>
    Programs.AdamRelu.relu_adam_limit hdl T hne hη hβ0 hβ1 hβ₂ hβ₂' hε hN1

theorem adam_relu_t_steps_limit_beta0_identity_holds : adam_relu_t_steps_limit_beta0_identity :=
  fun _ _ β₁ _ _ T hdl hne hη hβ hβ₂ hβ₂' hε =>
    Programs.AdamRelu.relu_adam_limit_beta0 hdl T hne hη (by simp [hβ]) (by simp [hβ]) hβ₂ hβ₂' hε hβ

theorem adam_relu_logistic_beta0_identity_holds : adam_relu_logistic_beta0_identity :=
  fun η β₂ ε T hη hβ₂ hβ₂' hε =>
    adam_relu_t_steps_limit_beta0_identity_holds Programs.GenX.dlogistic η 0 β₂ ε T
      Programs.GenX.lip_dlogistic (fun _ _ => Programs.GenX.dlogistic_ne_zero _) hη rfl hβ₂ hβ₂' hε

theorem adam_relu_null_h1_identity_holds : adam_relu_null_h1_identity :=
  fun _ _ _ _ _ T hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε _ hr =>
    Programs.AdamRelu.relu_null_h1_mom hdl T hne hη hβ0 hβ1 hβ₂ hβ₂' hε hr

theorem adam_relu_t_steps_limit_momentum_identity_holds : adam_relu_t_steps_limit_momentum_identity :=
  fun _ _ _ _ _ T hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε =>
    Programs.AdamRelu.relu_adam_limit_momentum hdl T hne hη hβ0 hβ1 hβ₂ hβ₂' hε

theorem adam_relu_logistic_identity_holds : adam_relu_logistic_identity :=
  fun η β₁ β₂ ε T hη hβ0 hβ1 hβ₂ hβ₂' hε =>
    adam_relu_t_steps_limit_momentum_identity_holds Programs.GenX.dlogistic η β₁ β₂ ε T
      Programs.GenX.lip_dlogistic (fun _ _ => Programs.GenX.dlogistic_ne_zero _) hη hβ0 hβ1 hβ₂ hβ₂' hε

theorem adam_relu_squared_identity_holds : adam_relu_squared_identity :=
  fun _ _ _ _ _ hy hη hβ0 hβ1 hβ₂ hβ₂' hε =>
    Programs.AdamRelu.relu_adam_limit_squared hy hη hβ0 hβ1 hβ₂ hβ₂' hε

end TensorEngine
