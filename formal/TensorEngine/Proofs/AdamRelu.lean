/- Proofs of the generated claim statements of area AdamRelu (`TensorEngine/Generated/AdamRelu.lean`, generated
   from `tensor_engine/claims/adam_relu.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/AdamRelu/`
   (pipeline: `Cfg`, `PW`, `RowPW`, `MasterMom`, `IdealSetup`, `IdealLLN`, `Heav`, `ClosePW`, `CloseRelu`,
   `LimitRelu`, `Ideal0`, `Exist`, `PivPos`, `PivRelu`, `NullRelu`, `Final`; round 5, momentum: `MomZero`,
   `NullMom`, `Momentum`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.AdamRelu
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.AdamRelu.Final
import TensorEngine.Proofs.AdamRelu.Momentum

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem adam_relu_outer_pair_identity_holds : adam_relu_outer_pair_identity :=
  fun _ _ _ _ _ _ hdl hβ₂ hβ₂' hε => Programs.AdamRelu.relu_pair hdl hβ₂ hβ₂' hε _

theorem adam_relu_nondegenerate_identity_holds : adam_relu_nondegenerate_identity :=
  fun _ _ _ _ _ T hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε =>
    ⟨Programs.AdamRelu.relu_nondegenerate hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε T,
      fun _ ht => Programs.AdamRelu.relu_null_h2 hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε T ht⟩

theorem adam_relu_t_steps_limit_identity_holds : adam_relu_t_steps_limit_identity :=
  fun _ _ _ _ _ T hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε hN1 =>
    Programs.AdamRelu.relu_adam_limit hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε T hN1

theorem adam_relu_t_steps_limit_beta0_identity_holds : adam_relu_t_steps_limit_beta0_identity :=
  fun _ _ β₁ _ _ T hdl hne hη hβ hβ₂ hβ₂' hε =>
    Programs.AdamRelu.relu_adam_limit_beta0 hdl hne hη (by simp [hβ]) (by simp [hβ]) hβ₂ hβ₂' hε T hβ

theorem dlogistic_ne_zero (f : ℝ) : Programs.GenX.dlogistic f ≠ 0 := by
  unfold Programs.GenX.dlogistic
  have : 0 < 1 + Real.exp f := by positivity
  exact neg_ne_zero.2 (inv_ne_zero this.ne')

theorem adam_relu_logistic_beta0_identity_holds : adam_relu_logistic_beta0_identity :=
  fun η β₂ ε T hη hβ₂ hβ₂' hε =>
    adam_relu_t_steps_limit_beta0_identity_holds Programs.GenX.dlogistic η 0 β₂ ε T
      Programs.GenX.lip_dlogistic dlogistic_ne_zero hη rfl hβ₂ hβ₂' hε

theorem adam_relu_null_h1_identity_holds : adam_relu_null_h1_identity :=
  fun _ _ _ _ _ T hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε _ hr =>
    Programs.AdamRelu.relu_null_h1_mom hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε T hr

theorem adam_relu_t_steps_limit_momentum_identity_holds : adam_relu_t_steps_limit_momentum_identity :=
  fun _ _ _ _ _ T hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε =>
    Programs.AdamRelu.relu_adam_limit_momentum hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε T

theorem adam_relu_logistic_identity_holds : adam_relu_logistic_identity :=
  fun η β₁ β₂ ε T hη hβ0 hβ1 hβ₂ hβ₂' hε =>
    adam_relu_t_steps_limit_momentum_identity_holds Programs.GenX.dlogistic η β₁ β₂ ε T
      Programs.GenX.lip_dlogistic dlogistic_ne_zero hη hβ0 hβ1 hβ₂ hβ₂' hε

end TensorEngine
