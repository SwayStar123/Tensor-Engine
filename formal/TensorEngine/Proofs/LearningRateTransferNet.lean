/- The executed GenX output as a function of the learning rate, and its limit moment. -/
import TensorEngine.Proofs.Programs.General.X.MlpTDefs

open MeasureTheory Set Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs.GenX

/-- The output of the executed network, with the learning rate left free. -/
def executedOutput (act dact dl : ℝ → ℝ) (T t n : ℕ)
    (Ws : Programs.Idx (tK T + 1) n → ℝ) (η : ℝ) : ℝ :=
  netOut act (tState act dact dl η T Ws t).2.1
    (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0]

/-- The corresponding deterministic limit moment. -/
def limitingOutput (act dact dl : ℝ → ℝ) (T t : ℕ) (η : ℝ) : ℝ :=
  ∫ ξ, tPsi act dact dl η T (outIdx T t)
      (fun c : Fin (outIdx T t) => pg (thetaStarG (tMat T) (tTr T) (fun _ => 1)
        (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T) (outIdx T t)) 4 c c)
      (zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (outIdx T t)
        (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T)
          (tPsi act dact dl η T) (tK T) (outIdx T t)) ξ) ∂(Programs.stdPi (outIdx T t))

end TensorEngine.LearningRateTransfer
