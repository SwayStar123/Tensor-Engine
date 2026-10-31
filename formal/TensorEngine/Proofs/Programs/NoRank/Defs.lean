/- NETSOR⊤+ without rank stability: definitions.

   `MomBdd G`: every empirical moment (1/n) Σ_i ‖G_i‖^q of a width-indexed array is bounded in probability. For a
   program with jointly pseudo-Lipschitz nonlinearities this is exactly what the master theorem at every test degree
   needs beyond the frozen-moment program (`NoRank/Master.lean`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.StableDegree.Defs
import TensorEngine.Proofs.Programs.Stability.Basic

open MeasureTheory ProbabilityTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

/-- Bounded empirical moments of every order, in probability. -/
def MomBdd {M k : ℕ} (G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ) : Prop :=
  ∀ q : ℕ, Stab.BddInProb (fun n Ws => (∑ i, ‖G n Ws i‖ ^ q) / n)

end TensorEngine.Programs.NoRank
