-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Cutoff
import TensorEngine.Proofs.BorelFeedback.Step
import TensorEngine.Proofs.BorelFeedback.Terminal
import TensorEngine.Proofs.Programs.Measurable.IdentifyRow

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

universe u

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded limLaw zRow)

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

/-- The two kinds of scalar instruction in the frozen law's recursion. -/
def FrozenScalarRecursion (P : Program M L) (K : ℕ) : Prop :=
  ∀ j, let t := (P.pop K).θ
    t j = match P.scalar j with
      | .map Φ => Φ (prior j t)
      | .moment ψ => ∫ u, ψ (u, prior j t) ∂(limLaw P.mat P.tr 1 P.freeze 1 (P.time j))

lemma scalar_recursion_frozen (h : Standing P K) : FrozenScalarRecursion P K := by
  sorry

lemma frozen_tp3_law (h : Standing P K) :
    limLaw P.mat P.tr 1 P.freeze 1 K =
      (stdPi K).map (zRow P.mat P.tr 1 P.freeze 1 K) := by
  sorry

/-- Prop. 1.5: square law identification with the existing TP3 expected-partial (normal-equations) Z.
    The scalar continuity and Borel hypotheses on unfrozen code are unused in this identification. -/
theorem borel_feedback_identification (h : Standing P K) :
    (∀ k ≤ K, (P.pop k).law = limLaw P.mat P.tr 1 P.freeze 1 k) ∧
    (P.pop K).law = (stdPi K).map (zRow P.mat P.tr 1 P.freeze 1 K) ∧
    FrozenScalarRecursion P K :=
  ⟨pop_eq_frozen h, (pop_eq_frozen h K le_rfl).trans (frozen_tp3_law h), scalar_recursion_frozen h⟩

end TensorEngine.BorelFeedback
