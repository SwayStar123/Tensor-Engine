import TensorEngine.Proofs.Programs.OuterNG.OTilde
import TensorEngine.Proofs.Programs.OuterNG.Staged.Defs

/-! Measurability of realized rows at a fixed scalar tuple. -/

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

variable {M V d : ℕ}

lemma measurable_rows (P : PrimitiveProgram M V d) (k : ℕ) (c : Fin d → ℝ) (n : ℕ) :
    Measurable fun x : PrimitiveDraw M V n => P.rows k c x :=
  (measurable_primitive_rows P k n).comp (measurable_id.prodMk measurable_const)

end TensorEngine.Programs.OuterNG
