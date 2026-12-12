/- Rate-ideal control of the pivots used at a given horizon or prefix. -/
import TensorEngine.Proofs.Programs.Degenerate.Defs

open MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Rate

open Limits (PseudoLipschitz)
open Programs.GenX
open Programs (cls cholRec matsLaw)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  {I : (ℕ → ℝ≥0∞) → Prop}

/-- Rank stability with rate I: every use u of a matrix used again before K whose limit pivot is zero has a nonzero
    empirical pivot only on events whose probabilities lie in I. `RankStableI ProbRate` is `RankStableG`. -/
def RankStableI (I : (ℕ → ℝ≥0∞) → Prop) {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ) : Prop :=
  ∀ u j, u < j → j < K → mat u = mat j →
    cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u = 0 →
      I fun n => matsLaw M n {Ws | empPivot mat tr σ φ ψ n u Ws ≠ 0}

/-- Every pivot before k0 that a later use (before K) of the same matrix divides by is nonzero in the limit, or
    nonzero at finite width only on events in I. -/
def PivotsOKI (I : (ℕ → ℝ≥0∞) → Prop) (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K k0 : ℕ) : Prop :=
  ∀ u j, u < j → j < K → u < k0 → mat u = mat j →
    cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u ≠ 0 ∨
      I fun n => matsLaw M n {Ws | empPivot mat tr σ φ ψ n u Ws ≠ 0}

lemma pivotsOKI_of_rankStableI {K : ℕ} (h : RankStableI I mat tr σ φ ψ K) (k0 : ℕ) :
    PivotsOKI I mat tr σ φ ψ K k0 := by
  intro u j huj hjK _ hm
  by_cases h0 : cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u = 0
  · exact Or.inr (h u j huj hjK hm h0)
  · exact Or.inl h0

end TensorEngine.Rate
