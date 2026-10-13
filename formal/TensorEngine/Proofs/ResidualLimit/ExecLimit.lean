/- The EXECUTED residual network's output after t ≤ T μP SGD steps converges in probability (corollary of the program
   limit `resT_limit` and the exact identification `rState_exec`). The output is a moment, so no degree restriction. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.ResidualLimit.ExecInv
import TensorEngine.Proofs.ResidualLimit.Limit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.ResNet

open TensorEngine.Programs.GenX

variable {act dact dl : ℝ → ℝ} {B : ℝ} (c ηu ηW ηv s0 σv : ℝ) (L T : ℕ)

theorem rExec_out_limit (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl) {t : ℕ} (ht : t ≤ T) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (L + 3) n {Ws | ε ≤ |netOut act c L
        (rState act dact dl c ηu ηW ηv s0 σv L T Ws t).2.1 (rState act dact dl c ηu ηW ηv s0 σv L T Ws t).1
        (rState act dact dl c ηu ηW ηv s0 σv L T Ws t).2.2
      - GenX.momStar (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl c ηu ηW ηv L T)
          (rPsi act dact dl c ηu ηW ηv L T) (tK L T) (iO L T t)|}) atTop (𝓝 0) := by
  intro ε hε
  have h := (resT_limit c ηu ηW ηv s0 σv L T ha hd hB hl).2 (iO L T t) (iO_lt_tK ht).le ε hε
  refine h.congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  rw [(rState_exec ht).1]

end TensorEngine.Programs.ResNet
