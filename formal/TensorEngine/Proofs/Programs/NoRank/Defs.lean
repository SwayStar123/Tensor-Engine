/- NETSOR⊤+ without rank stability: definitions.

   `MomBdd G`: every empirical moment (1/n) Σ_i ‖G_i‖^q of a width-indexed array is bounded in probability. For a
   program with jointly pseudo-Lipschitz nonlinearities this is exactly what the master theorem at every test degree
   needs beyond the frozen-moment program (`NoRank/Master.lean`). `RankStableOpp`: rank stability only at the uses whose
   Gram-Schmidt directions a later use of the opposite orientation reads (`NoRank/Opp.lean`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.StableDegree.Defs
import TensorEngine.Proofs.Programs.Stability.Basic
import TensorEngine.Proofs.Programs.Degenerate.Defs

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

/-- Bounded empirical moments of every order, in probability. -/
def MomBdd {M k : ℕ} (G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ) : Prop :=
  ∀ q : ℕ, Stab.BddInProb (fun n Ws => (∑ i, ‖G n Ws i‖ ^ q) / n)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- Rank stability at the uses followed (before K) by a use of the opposite orientation of their matrix: such a use
    with a zero limit pivot has a zero empirical pivot with probability → 1. -/
def RankStableOpp (K : ℕ) : Prop :=
  ∀ u j, u < j → j < K → mat u = mat j → tr u ≠ tr j →
    cholRec (cls mat tr) (GenX.gramG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u)) u u = 0 →
    Tendsto (fun n => matsLaw M n {Ws | GenX.empPivot mat tr σ φ ψ n u Ws ≠ 0}) atTop (𝓝 0)

end TensorEngine.Programs.NoRank
