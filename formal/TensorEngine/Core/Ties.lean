/- Exact copy ties (`copies.ties`): along a copy axis whose whole graph is permutation-symmetric, the loss is invariant
   under permuting a tied parameter's copies, so at the tied point every gradient is permutation-fixed and the update's
   difference between copies is exactly zero. Decided here from the traced graph along one axis (each op's tensors,
   whether its primitive treats every slice along the axis alike, and whether its parameter is indexed by the axis and
   drawn per copy; trusted as the traced graph and the primitives' `equivariant_at`), never from the engine's rules.
   Soundness: `Proofs/Core/Ties.lean`. Lean core only. -/

namespace TensorEngine.Core.Ties

/-- One op of the traced graph along one copy axis: its output and input tensors, whether its primitive treats every
    slice along the axis alike (`Primitive.equivariant_at`, jointly with a parameter indexed by the axis), and whether
    its parameter is indexed by the axis (`param`) with entries drawn per copy (`drawn`). -/
structure Op where
  out : Nat
  ins : List Nat
  equivariant : Bool
  param : Bool
  drawn : Bool

/-- An op touches the axis when its output, an input or its parameter carries it. -/
def Op.touches (on : Nat → Bool) (o : Op) : Bool := on o.out || o.ins.any on || o.param

/-- The axis is an exact tie: every op touching it is equivariant with no per-copy draw, no graph input and no loss
    boundary carries it. -/
def tie (ops : List Op) (on : Nat → Bool) (inputs losses : List Nat) : Bool :=
  ops.all (fun o => !o.touches on || (o.equivariant && !o.drawn)) && !inputs.any on && !losses.any on

end TensorEngine.Core.Ties
