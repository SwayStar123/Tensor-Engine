/- Moment and row-average convergence for continuous span cores. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.SpanBatch.Stab
import TensorEngine.Proofs.Programs.Degenerate.Frozen

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.SpanBatch

open MuonBatch (Cfg)

open Limits (PseudoLipschitz)

variable {C : Cfg} {c : ℕ → ℝ} {K : Core C.B} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}

/-- The limit moments of the executed program. -/
local notation "MS" => limitMoment C c K act dact dl η lam

/-- Each instruction reads only core entries continuous at its limiting moment prefix. -/
def ContinuousAtLimits (C : Cfg) (c : ℕ → ℝ) (K : Core C.B) (act dact : ℝ → ℝ)
    (dl : ℕ → ℝ → ℝ) (η lam : ℝ) : Prop :=
  ∀ k < C.lay.tK, ∀ w < C.lay.stepOf k / C.B, ∀ i j,
    ContinuousAt (fun m : Fin k → ℝ => K (eg m) w i j) (fun j : Fin k => momStar C.lay.tMat C.lay.tTr (fun _ => 1)
      (phi C c K act dact dl η lam) (psi C c K act dact dl η lam) C.lay.tK j)

/-- The frozen limit for the span program's moments and Lipschitz row averages. -/
theorem frozen_limit {Bd : ℝ} (ha : Lip act) (hd : Lip dact) (hdB : ∀ x, |dact x| ≤ Bd)
    (hl : ∀ b, Continuous (dl b)) (hK : ContinuousAtLimits C c K act dact dl η lam) :
    (∀ b < C.lay.tK, ∀ ε > 0, Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
        |moments C c K act dact dl η lam Ws b - MS b|}) atTop (𝓝 0)) ∧
    (∀ (f : (Fin C.lay.tK → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε > 0,
      Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
        |(∑ i, f (rows C c K act dact dl η lam Ws i)) / n
        - ∫ ξ, f (zG C.lay.tMat C.lay.tTr (fun _ => 1) (phi C c K act dact dl η lam) C.lay.tK
            (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (phi C c K act dact dl η lam)
              (psi C c K act dact dl η lam) C.lay.tK C.lay.tK) ξ) ∂(Programs.stdPi C.lay.tK)|})
        atTop (𝓝 0)) := by
  have h := netsorGenM_master_frozen_lt C.lay.tMat C.lay.tTr (fun _ => 1)
    (fun k hk => msStab_phi ha hd hdB hl (hK k hk))
    (fun b hb => avgStab_psi ha hd hdB hl (hK b hb))
  exact ⟨h.2, h.1⟩

end TensorEngine.Programs.GenX.SpanBatch
