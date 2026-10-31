/- NETSOR⊤+ without rank stability: the headline theorems (programs without transposes). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NoRank.Forward
import TensorEngine.Proofs.Programs.NoRank.Master

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- **NETSOR⊤+ without transposes: the master theorem at every degree and every moment, no rank hypothesis.** -/
theorem master_noTr (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) (K : ℕ) (htr : ∀ k < K, tr k = false) :
    (∀ p : ℕ, StableDeg.ConvDeg p (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws)
        (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K))) ∧
    ∀ b ≤ K, CvP (fun n => matsLaw M n)
      (fun n Ws => GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) b) (GenX.momStar mat tr σ φ ψ K b) :=
  master_of_momBdd mat tr σ φ ψ hφ hψ K (momBdd_noTr_jointPL mat tr σ φ ψ hφ hψ K htr)

end TensorEngine.Programs.NoRank
