-- owner: S-G5sq
import TensorEngine.Proofs.ProgramsModes.Measurable
import TensorEngine.Proofs.BorelFeedback.Master

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

universe u

open TensorEngine.Programs

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

/-- Global polynomial growth in both row and scalar norms. -/
def GlobalPoly {k l : ℕ} (F : Row k × Row l → ℝ) : Prop :=
  ∃ C : ℝ, ∃ p : ℕ, ∀ u t, |F (u,t)| ≤ C * (1 + ‖u‖ + ‖t‖) ^ p

/-- Global growth of the G-inputs, moment integrands and scalar maps. -/
def GlobalProgram (P : Program M L) (K : ℕ) : Prop :=
  P.integrands K (fun _ F => GlobalPoly F) ∧ ∀ j, match P.scalar j with
    | .moment _ => True
    | .map Φ => ∃ C : ℝ, ∃ p : ℕ, ∀ t, |Φ t| ≤ C * (1 + ‖t‖) ^ p

/-- Bounded tests, equivalently global polynomial growth of degree zero. -/
def BoundedTest {α : Type*} (F : α → ℝ) : Prop := ∃ B : ℝ, ∀ x, |F x| ≤ B

/-- The row array augmented by the shared output scalar vector. -/
def Program.augmented (P : Program M L) (n k : ℕ) (W : Idx M n → ℝ) (i : Fin n) : Row k × Row L :=
  (P.run n k W i, P.evalScalars (P.run n k W))

/-- Exchangeability is the repository's permutation-invariance predicate for a row law. -/
def AugmentedExchangeable (P : Program M L) (K : ℕ) : Prop :=
  ∀ n, Blocks.Exchangeable ((matsLaw M n).map (P.augmented n K))

/-- Encode an augmented row as a single finite row for the shared mode calculus. -/
def unpackAugmented {k l : ℕ} (u : Row (k+l)) : Row k × Row l :=
  (fun i => u (Fin.castAdd l i), fun j => u (Fin.natAdd k j))

/-- The finite-width law and frozen augmented limit for the shared mode calculus. -/
def Program.modeModel (P : Program M L) (k : ℕ) (hp : IsProbabilityMeasure (P.pop k).law) :
    ProgramsModes.RowModel (fun n => Idx M n → ℝ) (Row k) id (k+L) where
  law := matsLaw M
  row n W i := Fin.append (P.augmented n k W i).1 (P.augmented n k W i).2
  noise := (P.pop k).law
  limitRow u := Fin.append u (P.pop k).θ
  law_prob _ := inferInstance
  noise_prob := hp

/-- Admitted augmented observables, restricted to the requested growth regime. -/
def ModeTests (P : Program M L) (c : Coefficients L) (k : ℕ) (bounded : Bool) :
    Set (Row (k+L) → ℝ) :=
  {f | Measurable f ∧ (if bounded then BoundedTest f else Programs.Measurable.PolyBounded f) ∧
    H1 (P.reducedLaw k) (P.pop k).θ (P.comp c (fun x => f (Fin.append x.1 x.2)))}

/-- With the constant reduction, admit all full-row H1 observables without requiring user composition. -/
def ConstantModeTests (P : Program M L) (k : ℕ) (bounded : Bool) : Set (Row (k+L) → ℝ) :=
  {f | (if bounded then BoundedTest f else Programs.Measurable.PolyBounded f) ∧
    H1 (P.pop k).law (P.pop k).θ (fun x => f (Fin.append x.1 x.2))}

/-- Setwise convergence uniformly over the choice of one row (constant-coefficient branch only). -/
def SetwiseRows (P : Program M L) (K : ℕ) : Prop :=
  ∀ B : Set (Row K), MeasurableSet B → ∀ ε > 0, ∀ᶠ n in atTop, ∀ i : Fin n,
    |((matsLaw M n) {W | P.run n K W i ∈ B}).toReal - ((P.pop K).law B).toReal| < ε

lemma permute_feedback (h : Standing P K) : AugmentedExchangeable P K := by
  sorry

lemma mode_limit_prob (h : Standing P K) : IsProbabilityMeasure (P.pop K).law := by
  sorry

end TensorEngine.BorelFeedback
