/- NETSOR⊤+ without rank stability, every test degree, given bounded moments: `master_of_momBdd` (the executed
   program is close to its frozen program, `close_of_momBdd`, whose master theorem transfers) and its converse
   `master_iff_momBdd`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.Frozen
import TensorEngine.Proofs.Programs.NoRank.Close
import TensorEngine.Proofs.Programs.NoRank.Defs
import TensorEngine.Proofs.Programs.Stability.Transfer
import TensorEngine.Proofs.StableDegree.Upgrade

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- **NETSOR⊤+ master theorem at every degree, no rank hypothesis, given bounded moments.** -/
theorem master_of_momBdd (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) (K : ℕ)
    (hB : MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws)) :
    (∀ p : ℕ, StableDeg.ConvDeg p (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws)
        (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K))) ∧
    ∀ b ≤ K, CvP (fun n => matsLaw M n)
      (fun n Ws => GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) b) (GenX.momStar mat tr σ φ ψ K b) := by
  obtain ⟨hcl, hm⟩ := close_of_momBdd mat tr σ φ ψ hφ hψ le_rfl hB
  have hG := GenX.good_frozen_of_jointPL mat tr σ hψ (GenX.jointPL_phiFrozen_of mat tr σ hφ) (le_refl K)
  refine ⟨fun p => StableDeg.convDeg_of_weakTailUI hG.1 (fun f L hf ε hε => ?_) p (weakTailUI_of_momBdd hB p), hm⟩
  exact Stab.avg_limit_transfer _ _ hcl _ (hG.2 (fun u => ‖u‖ ^ 2) 1 1 Stab.pseudoLipschitz_normSq) hf _
    (hG.2 f L 1 hf) ε hε

/-- Bounded moments are necessary: the master theorem at every degree holds if and only if they do. -/
theorem master_iff_momBdd (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) (K : ℕ) :
    (∀ p : ℕ, StableDeg.ConvDeg p (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws)
        (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K)))
      ↔ MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) := by
  refine ⟨fun h q => ?_, fun h p => (master_of_momBdd mat tr σ φ ψ hφ hψ K h).1 p⟩
  cases q with
  | zero =>
      exact (tight_const (1 : ℝ)).mono (Eventually.of_forall fun n Ws => by simpa using div_self_le_one (n : ℝ))
  | succ q =>
      exact Stab.bddInProb_of_tendsto _ fun ε hε => h q _ _ (StableDeg.pseudoLipschitz_normPow q) ε hε

end TensorEngine.Programs.NoRank
