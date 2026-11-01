/- NETSOR⊤+ without rank stability: the master theorem for a program whose moment-coefficient factored form P′
   (`Rewrite.lean`) is in `RankStableOpp` (`master_of_rewrite`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NoRank.Opp
import TensorEngine.Proofs.Programs.NoRank.Rewrite

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

open GenX (JointPL)
open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ ω : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (u : ℕ) (c : (Fin u → ℝ) → ℝ)

/-- **Master theorem at every degree via a factored coefficient**: if σ_u φ_u = c ω_u and the rewritten program P′ is
    in `RankStableOpp`, P converges at every degree and every moment converges. -/
theorem master_of_rewrite {L : ℝ} {p : ℕ} (hu : ∀ m v, σ u * φ u m v = c m * ω u m v) (hc : PseudoLipschitz c L p)
    (hφ : JointPL φ) (hψ : JointPL ψ)
    (hω : ∃ (L' : ℝ) (p' : ℕ), PseudoLipschitz (fun v : Fin (u + u) → ℝ =>
      ω u (fun b => v (Fin.castAdd u b)) (fun d => v (Fin.natAdd u d))) L' p')
    (K : ℕ) (hRS : RankStableOpp mat tr (Function.update σ u 1) (rewritePhi u c ω φ) (rewritePsi u c ψ) K) :
    (∀ q : ℕ, StableDeg.ConvDeg q (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws)
        (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K))) ∧
    ∀ b ≤ K, CvP (fun n => matsLaw M n)
      (fun n Ws => GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) b) (GenX.momStar mat tr σ φ ψ K b) := by
  have hφ' := jointPL_rewritePhi hc hφ hω
  have hψ' := jointPL_rewritePsi hc hψ
  exact master_of_momBdd mat tr σ φ ψ hφ hψ K
    (momBdd_of_rewrite u c ω φ ψ mat tr hu hc hψ' (momBdd_of_rankStableOpp mat tr _ _ _ hφ' hψ' K hRS))

end TensorEngine.Programs.NoRank
