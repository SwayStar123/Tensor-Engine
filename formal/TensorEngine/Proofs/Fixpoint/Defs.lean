import Mathlib.Basic.Real.Basic
import Mathlib.Order.CompleteLattice.Basic

namespace TensorEngine.Fixpoint

/-- One variable's equation at a fixed ray: groups of pieces (a, c); the map is
    v ↦ max(0, max over groups of min over its pieces of c + a v) (`fixpoint._least`, `fixpoint._by_cells`). -/
abbrev Groups := List (List (ℝ × ℝ))

/-- `v` is a pre-fixed point in the range `v ≥ 0`: every group has a piece at most `v` (`fixpoint._holds`). -/
def Pre (gs : Groups) (v : ℝ) : Prop := 0 ≤ v ∧ ∀ g ∈ gs, ∃ p ∈ g, p.2 + p.1 * v ≤ v

/-- `v` is post-fixed: `v ≤ 0`, or some group's every piece is at least `v`. -/
def Post (gs : Groups) (v : ℝ) : Prop := v ≤ 0 ∨ ∃ g ∈ gs, ∀ p ∈ g, v ≤ p.2 + p.1 * v

/-- The candidates {0} ∪ {c / (1 - a) : a < 1} (`fixpoint._by_cells`). -/
noncomputable def candidates (gs : Groups) : List ℝ :=
  0 :: (gs.flatten.filter (fun p => decide (p.1 < 1))).map (fun p => p.2 / (1 - p.1))

end TensorEngine.Fixpoint
