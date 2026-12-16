/- Whether an op's selection names each input entry at most once, from the position maps its term applies
   (`defn.structure.position_moves`, the op line's `mv`). A term that does more than move entries (`none`), or applies a
   pick list or a padding that rereads entries, is not decided here: its `injective selection` stays the engine's. Trusted: the field, and that a `radix`,
   `drop`, `crop` or `range` move maps output positions to input positions injectively
   (`Proofs/Core/Selection.lean` composes them). Lean core only. -/

namespace TensorEngine.Core.Selection

/-- The move kinds that read each input position at most once (a pick list `table` and a reflecting, replicating or
    wrapping `pad` may repeat one). -/
def injectiveMove (kind : String) : Bool := ["radix", "drop", "crop", "range"].contains kind

/-- Every move of the term is of an injective kind (`none`: the term does more than move one input's entries). -/
def once : Option (List String) → Bool
  | some kinds => kinds.all injectiveMove
  | none => false

end TensorEngine.Core.Selection
