import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.History

open MeasureTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

def blockInputs (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x₀ : Inputs V n)
    (S : Rows n K) (w : Fin M) (t : Bool) : Matrix (Fin n) (Fin K) ℝ :=
  fun i k =>
    match P.step k with
    | .matMul u s _ => if u = w ∧ s = t then inputColumn P c x₀ S k i else 0
    | _ => 0

def spanProjection (A : Matrix (Fin n) (Fin K) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  projection ⟨fun k _ i => if h : k < K then A i ⟨k, h⟩ else 0, fun k => measurable_const⟩
    () K 0

/-- The Frobenius residual projection is the two commuting orthogonal projections on each matrix block. -/
lemma residual_two_sided (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x : PrimitiveDraw M V n)
    (K : ℕ) (H : Entries M n) (w : Fin M) :
    let S := matMulOutputs P K c x
    let QX := 1 - spanProjection (blockInputs P c x.1 S w false)
    let QU := 1 - spanProjection (blockInputs P c x.1 S w true)
    let R : Matrix (Fin n) (Fin n) ℝ := QU * Matrix.of (blk H w) * QX
    ∀ i j, blk ((1 - observedProjection P c x.1 S).mulVec H) w i j = R i j := by
  sorry

lemma leverage_le_diagonals (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x : PrimitiveDraw M V n)
    (K : ℕ) (e : Idx M n) :
    let S := matMulOutputs P K c x
    leverage P c x.1 S e ≤
      spanProjection (blockInputs P c x.1 S e.1 true) e.2.1 e.2.1 +
      spanProjection (blockInputs P c x.1 S e.1 false) e.2.2 e.2.2 := by
  sorry

end TensorEngine.Programs.OuterNG.Transcript
