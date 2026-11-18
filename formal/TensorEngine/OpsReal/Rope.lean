/- RoPE (`TensorEngine/Ops/Rope.lean`) over ℝ: each pair turned by `ropeTurn`, the inverse by the negated angle. -/
import TensorEngine.Ops.Rope
import TensorEngine.OpsReal

namespace TensorEngine.Ops

/-- The angle RoPE turns pair i by over ℝ: `ropeAngle`, negated when `inverse` (the transpose). -/
noncomputable def ropeTurn {h : ℕ} (freq : Fin h → ℝ) (scale : ℝ) (inverse : Bool) (t : ℕ) (i : Fin h) : ℝ :=
  if inverse then -ropeAngle freq scale t i else ropeAngle freq scale t i

theorem rope_left {h : ℕ} (freq : Fin h → ℝ) (scale : ℝ) (inverse : Bool) (t : ℕ) (x : Fin (h + h) → ℝ)
    (i : Fin h) :
    rope freq scale inverse t x (Fin.castAdd h i)
      = x (Fin.castAdd h i) * Real.cos (ropeTurn freq scale inverse t i)
        - x (Fin.natAdd h i) * Real.sin (ropeTurn freq scale inverse t i) := by
  cases inverse <;> simp only [rope, ropeTurn, Bool.false_eq_true, ↓reduceIte, Fin.addCases_left, cos_real,
    sin_real, Real.cos_neg, Real.sin_neg] <;> ring

theorem rope_right {h : ℕ} (freq : Fin h → ℝ) (scale : ℝ) (inverse : Bool) (t : ℕ) (x : Fin (h + h) → ℝ)
    (i : Fin h) :
    rope freq scale inverse t x (Fin.natAdd h i)
      = x (Fin.castAdd h i) * Real.sin (ropeTurn freq scale inverse t i)
        + x (Fin.natAdd h i) * Real.cos (ropeTurn freq scale inverse t i) := by
  cases inverse <;> simp only [rope, ropeTurn, Bool.false_eq_true, ↓reduceIte, Fin.addCases_right, cos_real,
    sin_real, Real.cos_neg, Real.sin_neg] <;> ring

end TensorEngine.Ops
