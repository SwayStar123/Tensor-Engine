-- owner: S-G5sq
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Probability.Distributions.Gaussian.Basic
import TensorEngine.Proofs.BorelFeedback.Envelope

open Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

/-- Rational interval cover at scale 2⁻ᵐ. -/
def rationalCover (q : ℕ ≃ ℚ) (m : ℕ) : Set ℝ :=
  ⋃ j : ℕ, let w := (2 : ℝ) ^ (-(m + j + 2 : ℤ))
    Set.Ioo ((q j : ℝ) - w) ((q j : ℝ) + w)

/-- Countable intersection of the open rational covers. -/
def selectorTarget (q : ℕ ≃ ℚ) : Set ℝ := ⋂ m, rationalCover q m

/-- Uniformly small Borel dilation into a specified dense null G-delta set. -/
def BaireSelection (q : ℕ ≃ ℚ) : Prop :=
  MeasurableSet (selectorTarget q) ∧ IsGδ (selectorTarget q) ∧ Dense (selectorTarget q) ∧
  volume (selectorTarget q) = 0 ∧
  ∀ l > 0, ∃ s : ({u : Row l // ∀ i, u i ≠ 0} × Set.Ioi (0 : ℝ)) → ℝ,
    Measurable s ∧ ∀ x, |s x| < min x.2.val (1/2) ∧
      ∀ i, (1 + s x) * x.1.val i ∈ selectorTarget q

lemma baire_target_regular (q : ℕ ≃ ℚ) :
    MeasurableSet (selectorTarget q) ∧ IsGδ (selectorTarget q) ∧ Dense (selectorTarget q) ∧
    volume (selectorTarget q) = 0 := by
  sorry

lemma baire_nested_selection (q : ℕ ≃ ℚ) (l : ℕ) (hl : 0 < l) :
    ∃ s : ({u : Row l // ∀ i, u i ≠ 0} × Set.Ioi (0 : ℝ)) → ℝ,
      Measurable s ∧ ∀ x, |s x| < min x.2.val (1/2) ∧
        ∀ i, (1 + s x) * x.1.val i ∈ selectorTarget q := by
  sorry

lemma borel_baire_selection (q : ℕ ≃ ℚ) : BaireSelection q :=
  ⟨(baire_target_regular q).1, (baire_target_regular q).2.1, (baire_target_regular q).2.2.1,
    (baire_target_regular q).2.2.2, baire_nested_selection q⟩

end TensorEngine.BorelFeedback
