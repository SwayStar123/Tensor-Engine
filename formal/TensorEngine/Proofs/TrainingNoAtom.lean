/- Proofs of the generated claim statements of area TrainingNoAtom (`TensorEngine/Generated/TrainingNoAtom.lean`, generated
   from `tensor_engine/claims/training_noatom.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/TrainingNoAtom/`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.TrainingNoAtom
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.TrainingNoAtom.Bounded
import TensorEngine.Proofs.TrainingNoAtom.HLimit
import TensorEngine.Proofs.TrainingNoAtom.Sharp

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem training_sgd_piecewise_linear_identity_holds : training_sgd_piecewise_linear_identity := by
  intro d α β η B ξs ϑ z
  exact ⟨Programs.TrainNoAtom.sgStep_eq_Lw α β η B ξs ϑ z, fun w hw => Programs.TrainNoAtom.Lw_injective hw⟩

theorem training_noatom_sgd_identity_holds : training_noatom_sgd_identity := by
  intro d α β η B ξs θ hθ x hx t
  exact Programs.TrainNoAtom.noAtom_sgd hθ hx t

theorem training_batch_sgd_relu_limit_identity_holds : training_batch_sgd_relu_limit_identity := by
  intro d α β η dloss B ξs hℓ hξ hθ
  exact Programs.TrainNoAtom.batchSGD_limit_twoSlope α β η dloss B ξs hℓ hξ hθ

theorem training_batch_sgd_relu_limit_bounded_identity_holds : training_batch_sgd_relu_limit_bounded_identity := by
  intro d α β η M dloss B ξs hℓ hM hξ hsmall
  refine Programs.TrainNoAtom.batchSGD_limit_twoSlope α β η dloss B ξs hℓ hξ ?_
  refine Programs.TrainNoAtom.nonDeg_of_bound (M := M) (fun p => ?_) hsmall
  have h := Programs.Training.progStar_eq (fun p => dloss (p % B))
    (Programs.Training.fRowB (Programs.TrainNoAtom.twoSlope α β) (Programs.TrainNoAtom.slope α β) η B ξs)
    (Programs.Training.fRowB_congr _ _ η B ξs) p
  exact (show Programs.Training.thetaStarB _ _ dloss η B ξs p = _ from h) ▸ hM _ _

theorem training_batch_sgd_relu_limit_horizon_identity_holds : training_batch_sgd_relu_limit_horizon_identity := by
  intro d α β η dloss B ξs T hB hℓ hξ hθ
  exact Programs.TrainNoAtom.batchSGD_limit_twoSlope_le α β η dloss B ξs T hB hℓ hξ hθ

theorem training_adam_relu_limit_horizon_identity_holds : training_adam_relu_limit_horizon_identity := by
  intro d α β η ε β₁ β₂ M dloss B ξs T hB hℓ hM0 hθ hξ hβ₁ hβ₁' hβ₂ hβ₂' hε hlip
  exact Programs.TrainNoAtom.adamT_limit_twoSlope_le α β η ε β₁ β₂ M dloss B ξs T hB hℓ hM0 hθ hξ hβ₁ hβ₁' hβ₂ hβ₂' hε
    hlip

theorem training_noatom_sgd_sharp_identity_holds : training_noatom_sgd_sharp_identity := by
  intro η hη
  exact ⟨Programs.TrainNoAtom.nonDeg_fails hη, Programs.TrainNoAtom.atom_of_degenerate hη⟩

end TensorEngine
