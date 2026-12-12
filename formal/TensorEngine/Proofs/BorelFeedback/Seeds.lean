import TensorEngine.Proofs.BorelFeedback.Stage

open Finset MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC retained)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

/-- Retained input indices in the current step's opposite class. -/
def Program.opposite (P : Program M L) (k : ℕ) : Finset ℕ :=
  retained P.mat P.tr 1 P.freeze (P.pop k).law (oppClass P.mat P.tr k)

/-- Seed tests for same- and opposite-class Grams, input correlations, and opposite-row fourth moments. -/
def SeedTest (P : Program M L) (k : ℕ) : Set (Row k × Row L → ℝ) :=
  let X := P.same k
  let U := retained P.mat P.tr 1 P.freeze (P.pop k).law (oppClass P.mat P.tr k)
  let x := fun a (p : Row k × Row L) => P.inputAt a p.1 p.2
  {F | (∃ a ∈ insert k X, ∃ b ∈ insert k X, F = fun p => x a p * x b p) ∨
    (∃ a ∈ U, ∃ b ∈ U, F = fun p => x a p * x b p) ∨
    (∃ a ∈ U, ∃ b ∈ insert k X, F = fun p => eg p.1 a * x b p) ∨
    F = fun p => (∑ a ∈ U, x a p ^ 2) ^ 2}

/-- Every seed converges on the current rank event R_k before this event is narrowed to R_(k+1). -/
def SeedRates (P : Program M L) (q : StagePolicy L) (k : ℕ) : Prop :=
  ∀ F ∈ SeedTest P k, ∀ ε > 0, resRate (k := k) fun _ =>
    (P.resampled ⁻¹' (q.event P)) ∩ {E | ε ≤ |P.stat F (P.resampled E) - P.center F|}

end TensorEngine.BorelFeedback
