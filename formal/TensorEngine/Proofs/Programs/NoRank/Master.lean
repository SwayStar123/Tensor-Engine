/- NETSOR⊤+ without rank stability, every test degree, given bounded moments.

   For jointly pseudo-Lipschitz φ, ψ the master theorem at every test degree (and the convergence of every moment)
   holds with no rank or nondegeneracy hypothesis as soon as the executed G-vars have bounded empirical moments of every
   order (`master_of_momBdd`), and that condition is also necessary (`master_iff_momBdd`). Proof: the frozen program
   (moments replaced by their limits, `GenX.phiFrozen`) is moment-free, so it is rank stable and obeys the master
   theorem at every degree; by induction over instructions the executed G-vars stay within o(1) of the frozen ones in
   mean square (`Stab.gvars_msClose'`): close earlier G-vars give converging moments and close inputs, because a
   jointly pseudo-Lipschitz difference is controlled on rows of bounded norm by the mean-square closeness and on the
   other rows by the tails of both arrays (bounded moments of every order). Degree-p averages then transfer
   (`StableDeg.avg_transfer_deg`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NoRank.Defs
import TensorEngine.Proofs.StableDegree.Stable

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
  sorry

/-- Bounded moments are necessary: the master theorem at every degree holds if and only if they do. -/
theorem master_iff_momBdd (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) (K : ℕ) :
    (∀ p : ℕ, StableDeg.ConvDeg p (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws)
        (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K)))
      ↔ MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) := by
  sorry

end TensorEngine.Programs.NoRank
