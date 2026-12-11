import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Fibre

open MeasureTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

/-- Coefficient synthesis is measured before taking norms, with a separate singleton-column bound. -/
def FrameBound {I H : Type*} [Fintype I] [NormedAddCommGroup H] [NormedSpace ℝ H]
    (A : I → H) (n h : ℕ) (B : ℝ) : Prop :=
  (∀ t : I → ℝ, ‖∑ e, t e • A e‖ ≤ B * (n : ℝ)^(-(h : ℝ) / 2) * Real.sqrt (dotProduct t t)) ∧
    ∀ e, ‖A e‖ ≤ B * (n : ℝ)^(-((h : ℝ) + 1) / 2)

/-- One program-order induction carries register and G-var tangents and both frame estimates. -/
lemma row_fibre_frame (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ) :
    ∃ C : ℝ, ∃ D : ℕ, 0 ≤ C ∧ ∀ k ≤ K, ∀ n > 0,
      ∃ A : PrimitiveDraw M V n → Fin (k + 1) → Idx M n → EuclideanSpace ℝ (Fin n × Fin (k + k)),
        (∀ h e, Measurable fun x => A x h e) ∧
        ∀ x, (∀ v e, rowTangent P k c (shiftedDraw P K c x e v) e =
          ∑ h, v^h.val • A x h e) ∧
        ∀ h, FrameBound (A x h) n h (C * (frameSize P K c x)^D) := by
  sorry

/-- The ambient Jacobian in unit-entry coordinates is polynomial along each residual fibre. -/
lemma transcript_fibre_frame (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ) :
    ∃ C : ℝ, ∃ D : ℕ, 0 ≤ C ∧ ∀ n > 0,
      ∃ A : PrimitiveDraw M V n → Fin (K + 1) → Idx M n → EuclideanSpace ℝ (Fin n × Fin K),
        (∀ h e, Measurable fun x => A x h e) ∧
        ∀ x, (∀ v e, transcriptTangent P K c (shiftedDraw P K c x e v) e =
          ∑ h, v^h.val • A x h e) ∧
        ∀ h, FrameBound (A x h) n h (C * (frameSize P K c x)^D) := by
  sorry

end TensorEngine.Programs.OuterNG.Transcript
