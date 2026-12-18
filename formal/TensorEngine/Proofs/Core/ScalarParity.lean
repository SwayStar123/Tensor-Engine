/- `Core/ScalarParity.lean`'s `oddSlots`: exactly the input slots, and the parameter's where the op has one, at which
   the output node's parity (`outParity`) is odd. Structural: about the parity table, not the term's value. -/
import TensorEngine.Core.ScalarParity

namespace TensorEngine.Core.Scalar

theorem mem_oddSlots_some {p : Program} {param : Bool} {k : Nat} :
    some k ∈ oddSlots p param ↔ k < p.arity ∧ outParity p k = .odd := by
  unfold oddSlots
  split <;> simp

theorem mem_oddSlots_none {p : Program} {param : Bool} :
    none ∈ oddSlots p param ↔ param = true ∧ outParity p p.arity = .odd := by
  unfold oddSlots
  split <;> simp_all

end TensorEngine.Core.Scalar
