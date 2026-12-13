/- Proofs of the generated claim statements of area AdamRelu (`TensorEngine/Generated/AdamRelu.lean`, generated
   from `tensor_engine/claims/adam_relu.py`). One `<claim>_identity_holds` per claim. Every limit claim is the relu
   batch limit (`AdamBatch.adam_batch_relu_limit_disjoint`) at B = d = 1 read on the Adam MLP (`AdamRelu/Final.lean`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.AdamRelu
import TensorEngine.Proofs.AdamRelu.Final

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem adam_relu_outer_pair_identity_holds : adam_relu_outer_pair_identity :=
  fun _ _ _ _ _ _ hdl hβ₂ hβ₂' hε => Programs.AdamRelu.relu_pair hdl _ hβ₂ hβ₂' hε

theorem adam_relu_null_h2_identity_holds : adam_relu_null_h2_identity :=
  fun _ _ _ _ _ T hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε _ ht =>
    Programs.AdamRelu.relu_null_h2 hdl T hne hη hβ0 hβ1 hβ₂ hβ₂' hε ht

theorem adam_relu_t_steps_limit_identity_holds : adam_relu_t_steps_limit_identity :=
  fun _ _ _ _ _ T hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε _ =>
    Programs.AdamRelu.relu_adam_limit hdl T hne hη hβ0 hβ1 hβ₂ hβ₂' hε

theorem adam_relu_t_steps_limit_beta0_identity_holds : adam_relu_t_steps_limit_beta0_identity :=
  fun _ _ β₁ _ _ T hdl hne hη hβ hβ₂ hβ₂' hε =>
    Programs.AdamRelu.relu_adam_limit hdl T hne hη (by simp [hβ]) (by simp [hβ]) hβ₂ hβ₂' hε

theorem adam_relu_logistic_beta0_identity_holds : adam_relu_logistic_beta0_identity :=
  fun η β₂ ε T hη hβ₂ hβ₂' hε =>
    adam_relu_t_steps_limit_beta0_identity_holds Programs.GenX.dlogistic η 0 β₂ ε T
      Programs.GenX.lip_dlogistic (fun _ _ => Programs.GenX.dlogistic_ne_zero _) hη rfl hβ₂ hβ₂' hε

theorem adam_relu_null_h1_identity_holds : adam_relu_null_h1_identity :=
  fun _ _ _ _ _ T hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε _ hr =>
    Programs.AdamRelu.relu_null_h1 hdl T hne hη hβ0 hβ1 hβ₂ hβ₂' hε hr

theorem adam_relu_t_steps_limit_momentum_identity_holds : adam_relu_t_steps_limit_momentum_identity :=
  fun _ _ _ _ _ T hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε =>
    Programs.AdamRelu.relu_adam_limit hdl T hne hη hβ0 hβ1 hβ₂ hβ₂' hε

theorem adam_relu_logistic_identity_holds : adam_relu_logistic_identity :=
  fun η β₁ β₂ ε T hη hβ0 hβ1 hβ₂ hβ₂' hε =>
    adam_relu_t_steps_limit_momentum_identity_holds Programs.GenX.dlogistic η β₁ β₂ ε T
      Programs.GenX.lip_dlogistic (fun _ _ => Programs.GenX.dlogistic_ne_zero _) hη hβ0 hβ1 hβ₂ hβ₂' hε

theorem adam_relu_squared_identity_holds : adam_relu_squared_identity :=
  fun _ _ _ _ _ hy hη hβ0 hβ1 hβ₂ hβ₂' hε =>
    Programs.AdamRelu.relu_adam_limit ⟨1, zero_le_one, fun a b => by rw [sub_sub_sub_cancel_right, one_mul]⟩ 1
      (fun t ht => by
        rw [Nat.lt_one_iff.1 ht, Programs.AdamMlp.outStar_zero (Programs.GenX.Lip.continuous Programs.GenX.lip_relu)]
        simpa using hy) hη hβ0 hβ1 hβ₂ hβ₂' hε

end TensorEngine
