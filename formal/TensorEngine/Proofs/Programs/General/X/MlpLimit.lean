/- The one-step MLP limit for nondegenerate programs. -/
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Programs.General.X.MRowCvp

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {act dact dl : ℝ → ℝ} (ρ s η : ℝ)

/-- **One μP SGD step of an MLP with an n x n hidden matrix, in the limit.** For act, act', ℓ' Lipschitz with
    act ≢ 0, act' ≢ 0 and ℓ'(0) ≠ 0 (tanh, gelu, silu; logistic loss, squared loss with target y ≠ 0; the limit output
    at initialisation is 0, `mlp_m4_zero`), the program is nondegenerate, so every
    pseudo-Lipschitz average of its seven G-vars (e.g. the first-layer feature change on ξ̄,
    h̄1' − h̄1 = −η ρ g5 act'(g0)) and each of its moments (f, ms(δh2), ⟨act(h1), act(h̄1')⟩_n, and the output after
    the step f') converge in probability to their limits. -/
theorem mlp_step_limit (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hact : ∃ x, act x ≠ 0)
    (hdact : ∃ y, dact y ≠ 0) (hdl : dl 0 ≠ 0) :
    NonDegenerateG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 ∧
    (∀ (f : (Fin 7 → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw 5 n {Ws | ε ≤ |(∑ i, f (gvarsT mlpMat mlpTr
          (xM (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η)) n 7 Ws i)) / n
        - ∫ ξ, f (zG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) 7
            (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 7) ξ)
          ∂(stdPi 7)|}) atTop (𝓝 0)) ∧
    (∀ b ≤ 7, ∀ ε > 0, Tendsto (fun n => matsLaw 5 n {Ws | ε ≤ |momF (mlpPsi act dact dl ρ s η)
        (gvarsT mlpMat mlpTr (xM (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η)) n 7 Ws) b
        - ∫ ξ, mlpPsi act dact dl ρ s η b
            (fun c : Fin b => pg (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η)
              (mlpPsi act dact dl ρ s η) 7 b) 4 c c)
            (zG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) b
              (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 b) ξ)
          ∂(stdPi b)|}) atTop (𝓝 0)) := by
  have hφ := jointPL_mlpPhi ρ s η ha hd hl
  have hψ := jointPL_mlpPsi ρ s η ha hd hl
  have hND := mlp_nonDegenerate ρ s η ha hd hl hact hdact hdl
  exact ⟨hND, netsorGenM_master mlpMat mlpTr (fun _ => 1) hφ hψ 7 hND,
    fun b hb => netsorGenM_moments mlpMat mlpTr (fun _ => 1) hφ hψ 7 hND hb⟩

end TensorEngine.Programs.GenX
