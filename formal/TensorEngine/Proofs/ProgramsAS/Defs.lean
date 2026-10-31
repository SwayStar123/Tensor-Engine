/- Almost-sure master theorem: the definitions the statements of area ProgramsAS are about.

   A `RateIdeal` is a class of null sequences of bad-event probabilities closed under what the in-probability proof
   uses (eventual domination of a probability sequence, sums) and containing the iid fourth-moment LLN rate C/(n+1)².
   The in-probability proof of the NETSOR⊤+ master theorem then runs unchanged in any rate ideal. Instances:
   `ProbRate` (→ 0: the existing theorems), `SummableRate` (complete convergence: a.s. under every coupling of the
   widths, and under Yang's product coupling equivalent to a.s.), `InvSqRate` (O(n⁻²)).
   `RankStableI I` is `GenX.RankStableG` with its pivot events in I (`RankStableI ProbRate` is `RankStableG`). -/
import TensorEngine.Proofs.Programs.Degenerate.Defs

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

/-- A class of null sequences closed under eventual domination of a sequence bounded by 1 and under sums, containing
    C/(n+1)² for every finite C. -/
structure RateIdeal (I : (ℕ → ℝ≥0∞) → Prop) : Prop where
  null : ∀ {a}, I a → Tendsto a atTop (𝓝 0)
  mono : ∀ {a b : ℕ → ℝ≥0∞}, (∀ n, a n ≤ 1) → (∀ᶠ n in atTop, a n ≤ b n) → I b → I a
  add : ∀ {a b}, I a → I b → I (a + b)
  inv_sq : ∀ C : ℝ≥0∞, C ≠ ∞ → I fun n => C / ((n : ℝ≥0∞) + 1) ^ 2

/-- Convergence in probability. -/
def ProbRate (a : ℕ → ℝ≥0∞) : Prop := Tendsto a atTop (𝓝 0)

/-- Complete convergence. -/
def SummableRate (a : ℕ → ℝ≥0∞) : Prop := ∑' n, a n ≠ ∞

/-- Rate n⁻². -/
def InvSqRate (a : ℕ → ℝ≥0∞) : Prop := ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n : ℕ, 1 ≤ n → a n ≤ C / (n : ℝ≥0∞) ^ 2

/-- Rank stability with rate I: every use u of a matrix used again before K whose limit pivot is zero has a nonzero
    empirical pivot only on events whose probabilities lie in I. -/
def RankStableI (I : (ℕ → ℝ≥0∞) → Prop) {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ) : Prop :=
  ∀ u j, u < j → j < K → mat u = mat j →
    Programs.cholRec (Programs.cls mat tr)
        (Programs.GenX.gramG mat tr σ φ u (Programs.GenX.thetaStarG mat tr σ φ ψ K u)) u u = 0 →
      I fun n => Programs.matsLaw M n {Ws | Programs.GenX.empPivot mat tr σ φ ψ n u Ws ≠ 0}

end TensorEngine.ProgramsAS
